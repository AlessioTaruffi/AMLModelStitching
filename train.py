import os, csv, json, math, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

# ----------------- utils base -----------------
def set_seed(seed: int):
    '''
    Fissa il seed per random, numpy e torch (CPU + GPU).
    fatto per rendere gli esperimenti riproducibili.
    '''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def l2_normalize_rows_np(X, eps=1e-8):
    '''
    Normalizza le righe di X a norma L2 unitaria
    '''
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (nrm + eps)

def standard_scaler_fit(X):
    '''
    Calcola media e std di X per feature
    Returns: mean (1, d), std (1, d)
    '''
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return mean, std

def standard_scaler_apply(X, mean, std):
    '''
    Applica standard scaling a X
    '''
    return (X - mean) / std

def standard_scaler_invert(Xs, mean, std):
    '''
    Inverte standard scaling su Xs
    '''
    return Xs * std + mean

def labels_to_indices(labels: np.ndarray, tr_npz) -> np.ndarray:
    '''
    Converte le label delle caption in indici interi
    Gestisce i seguenti casi:
    - 1D interi: usa direttamente
    - 1D stringhe: mappa tramite images/names nel file npz
    - 2D one-hot: prende argmax lungo l'asse 1
    '''
    arr = labels
    if arr.ndim == 1:
        if arr.dtype.kind in "iu":
            return arr.astype(int)
        if arr.dtype.kind in ("U", "S", "O"):
            names = tr_npz["images/names"]
            name_to_idx = {str(n): i for i, n in enumerate(names.tolist())}
            return np.array([name_to_idx[str(x)] for x in arr], dtype=int)
        raise ValueError("labels 1D con dtype non gestito.")
    elif arr.ndim == 2:
        return np.asarray(arr).argmax(axis=1).astype(int)
    else:
        raise ValueError(f"labels con ndim={arr.ndim} non gestito.")

def build_image_level_pairs(cap_emb_all, img_emb_all, cap2img_idx_all, stat="mean"):
    '''
    Costruisce coppie a livello di immagine 
    Se una immagine ha più caption, aggrega le loro embedding
    Input: embedding delle caption, embedding delle immagini, mapping caption-immagine
    Output: 
        X_A_img: embedding testuali aggregati per immagine (mean o median)
        Y_B_img: embedding immagine corrispondenti.
    '''
    Ni = img_emb_all.shape[0]
    d_text = cap_emb_all.shape[1]
    if stat == "mean":
        sums = np.zeros((Ni, d_text), dtype=cap_emb_all.dtype)
        counts = np.zeros(Ni, dtype=int)
        for i, img_idx in enumerate(cap2img_idx_all):
            sums[img_idx] += cap_emb_all[i]
            counts[img_idx] += 1
        counts[counts == 0] = 1
        X_A_img = sums / counts[:, None]
    else:
        buckets = [[] for _ in range(Ni)]
        for i, img_idx in enumerate(cap2img_idx_all):
            buckets[img_idx].append(cap_emb_all[i])
        X_A_img = np.vstack([
            np.median(np.vstack(b), axis=0) if b else np.zeros(d_text, dtype=cap_emb_all.dtype)
            for b in buckets
        ])
    Y_B_img = img_emb_all
    return X_A_img, Y_B_img

def orthogonal_procrustes_np(Xa, Yb):
    '''
    risolve il problema di Procrustes ortogonale min ||Xa R - Yb||_F s.t. R^T R = I

    '''
    U, S, Vt = np.linalg.svd(Xa.T @ Yb, full_matrices=False)
    R = U @ Vt
    return R

# ----------------- PCA opzionale -----------------
def fit_pca_np(X, k):
    '''
    PCA semplice via SVD su X
    Centra X, calcola SVD, prende i primi k autovettori
    Restituisce media e matrice di proiezione 
    '''
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:k].T  # d x k
    return mu, W

def apply_pca_np(X, mu, W):
    '''
    Applica PCA a X usando mu e W
    '''
    return (X - mu) @ W

def invert_pca_np(Z, mu, W):
    '''
    Inverte PCA, X ≈ Z @ W.T + mu.
    '''
    return Z @ W.T + mu

# ----------------- modello -----------------
class Translator(nn.Module):
    '''
    Classe che implementa il traduttore da spazio testo a spazio immagine
    Gestisce tre tipi di modelli: lineare, affine, MLP
    '''
    def __init__(self, d_in, d_out, kind="linear", hidden=1024, dropout=0.0):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.net = nn.Linear(d_in, d_out, bias=False)
        elif kind == "affine":
            self.net = nn.Linear(d_in, d_out, bias=True)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden, bias=True),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, d_out, bias=True),
            )
        else:
            raise ValueError("kind non supportato")
    def forward(self, x):
        return self.net(x)

# ----------------- CLIP-style loss & head -----------------
class ClipContrastiveHead(nn.Module):
    '''
    Temperatura apprendibile in stile CLIP
    Mantiene un parametro scalare che scala i logit delle similarità coseno
    '''
    def __init__(self, init_logit_scale=math.log(1/0.05), max_scale=100.0):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(init_logit_scale))
        self.max_scale = max_scale
    def forward(self):
        return self.logit_scale.clamp(max=math.log(self.max_scale)).exp() #scala positiva clampata

def clip_contrastive_loss(pred, target, logit_scale, label_smoothing=0.0):
    """
    Loss contrastuiva in stile CLIP
    Input:
    pred: embedding predetti (B, d)
    target: embedding immagine ground-truth (B, d)
    logit_scale: scala positiva 
    label_smoothing: opzionale smoothing delle label per la CE

    Processo:
    1. normalizza L2 entrambe le matrici
    2. costruisce la matrice di logit (similarità coseno scalata)
    3. usa cross-entropy sia per pred->target che target->pred
    4. media le due direzioni
    """
    pred = nn.functional.normalize(pred, dim=1)
    target = nn.functional.normalize(target, dim=1)
    logits = (pred @ target.t()) * logit_scale  # (B,B)
    labels = torch.arange(logits.size(0), device=logits.device)

    if label_smoothing and label_smoothing > 0.0:
        ce = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))
        loss_i = ce(logits, labels)
        loss_t = ce(logits.t(), labels)
    else:
        loss_i = nn.functional.cross_entropy(logits, labels)
        loss_t = nn.functional.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_i + loss_t)

# ----------------- training utils -----------------
def cosine_loss(pred, target, eps=1e-8):
    '''
    Loss basata su 1 - cosine_similarity medio tra pred e target
    Usata come alternativa alla CLIP loss (se il parametro relativo é False)
    '''
    pred = pred / (pred.norm(dim=1, keepdim=True) + eps)
    target = target / (target.norm(dim=1, keepdim=True) + eps)
    return 1.0 - (pred * target).sum(dim=1).mean()

def mse_loss(pred, target):
    '''
    Mean Squared Error standard tra pred e target
    '''
    return nn.functional.mse_loss(pred, target)

def ortho_regularizer_linear(weight):
    """
    Regolarizzatore che penalizza deviazioni da W^T W = I
    per layer lineari senza bias.

    Se W ha shape (d_out, d_in), W^T W ≈ I (d_in x d_in)
    implica colonne praticamente ortonormali.
    """
    I = torch.eye(weight.shape[1], device=weight.device, dtype=weight.dtype)
    return ((weight.t() @ weight) - I).pow(2).sum()


def train_epoch(model, loader, opt, device, use_clip_loss, temp_head,
                lambda_mse=0.0, lambda_cos=0.0, lambda_ortho=0.0,
                label_smoothing=0.0, grad_accum_steps=1):
    '''
    Funzione che esegue un'epoca di training

    model: Translator
    loader: DataLoader su (X, Y)
    opt: optimizer AdamW
    use_clip_loss: se True usa CLIP loss, altrimenti cosine + (MSE/cos add.)
    temp_head: oggetto ClipContrastiveHead (se usato)
    lambda_*: pesi per MSE, cosine addizionale e regolare ortogonale
    grad_accum_steps: numero di batch su cui accumulare i gradienti prima di fare un opt.step() (effettivamente aumenta la batch size)
    '''
    model.train()
    total = 0.0
    opt.zero_grad()
    for step, (xb, yb) in enumerate(loader, start=1):
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)

        if use_clip_loss:
            loss = clip_contrastive_loss(pred, yb, temp_head(), label_smoothing=label_smoothing)
        else:
            loss = cosine_loss(pred, yb)
            if lambda_mse > 0:
                loss = loss + lambda_mse * mse_loss(pred, yb)
            if lambda_cos > 0:
                loss = loss + lambda_cos * cosine_loss(pred, yb)

        if lambda_ortho > 0 and isinstance(model.net, nn.Linear) and model.net.bias is None:
            loss = loss + lambda_ortho * ortho_regularizer_linear(model.net.weight)

        loss = loss / grad_accum_steps
        loss.backward()

        if step % grad_accum_steps == 0:
            opt.step()
            opt.zero_grad()

        total += loss.item() * xb.size(0) * grad_accum_steps
    return total / len(loader.dataset)

@torch.no_grad()
def eval_epoch(model, loader, device, use_clip_loss, temp_head, label_smoothing=0.0):
    '''
    Valutazione su un'epoca, calcola la loss media su validation (CLIP o cosine)
    '''
    model.eval()
    total = 0.0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        if use_clip_loss:
            loss = clip_contrastive_loss(pred, yb, temp_head(), label_smoothing=label_smoothing)
        else:
            loss = cosine_loss(pred, yb)
        total += loss.item() * xb.size(0)
    return total / len(loader.dataset)

@torch.no_grad()
def cosine_on_arrays(pred_np, tgt_np, eps=1e-8):
    '''
    Calcola la cosine similarity media tra due array
    Usato per valutare la qualitá sulla validation nello spazio originale
    '''
    pred = pred_np / (np.linalg.norm(pred_np, axis=1, keepdims=True) + eps)
    tgt  = tgt_np  / (np.linalg.norm(tgt_np,  axis=1, keepdims=True) + eps)
    return float(np.mean(np.sum(pred * tgt, axis=1)))

# ----------------- main pipeline -----------------
def run(config: dict) -> str:
    '''
    Pipeline completa di training, inferenza e salvatagglio della submission
    Insomma: la ciccia del codice :)

    Passi principali:
    1) Legge config 
    2) Carica train/test e costruisce le coppie testo - immagine:
       - opzionale aggregazione per immagine
       - eventualmente sottocampiona il train
    3) Standardizza separatamente spazio testo e immagini 
    4) Applica opzionale PCA
    5) Split train/validation, shuffle, calcola Procrustes per avere un
       inizializzatore ortogonale R_init
    6) Costruisce il modello Translator (MLP, affine o linear) e inizializza:
       - con R_init per linear/affine
       - Xavier per MLP
    7) Prepara DataLoader per train/val, crea ClipContrastiveHead se serve,
       e configura optimizer AdamW (con/no weight decay su certi parametri)
    8) Esegue training con early stopping sulla validation loss tenendo traccia del best_state e best temperatura
    9) Dopo il training ricarica i pesi migliori
    10) Calcola predizioni su validation, inverte PCA/Scaler e computa la cosine similarity media
    11) Calcola le predizioni sul test (stessa catena di pre-processing) invertendo trasformazioni e normalizza L2 per la submission.
    12) Salva il CSV finale come da specifiche
    Returns: path del file di submission salvato e pianti di gioia in caso di successo.
    '''
    train_npz = config.get("train_npz", "train/train/train.npz")
    test_npz  = config.get("test_npz",  "test/test.clean.npz")
    a_key     = config.get("a_key", "captions/embeddings")
    b_key     = config.get("b_key", "images/embeddings")
    id_key    = config.get("id_key", "captions/ids")

    aggregate_by_image = config.get("aggregate_by_image", False)  # default: caption-level
    aggregate_stat     = config.get("aggregate_stat", "mean")
    use_pca            = config.get("use_pca", False)
    pca_dim            = config.get("pca_dim", 512)

    model_kind   = config.get("model_kind", "linear")  # "linear" | "affine" | "mlp"
    hidden       = config.get("hidden", 1024)
    dropout      = config.get("dropout", 0.0)

    # training
    val_ratio    = config.get("val_ratio", 0.1)
    batch_size   = config.get("batch_size", 512)
    epochs       = config.get("epochs", 200)
    lr           = config.get("lr", 1e-3)
    weight_decay = config.get("weight_decay", 1e-5)
    lambda_mse   = config.get("lambda_mse", 0.0)
    lambda_cos   = config.get("lambda_cos", 0.0)
    lambda_ortho = config.get("lambda_ortho", 1e-3) if model_kind=="linear" else 0.0
    early_patience = config.get("early_patience", 15)

    # CLIP options
    use_clip_loss   = config.get("use_clip_loss", True)
    label_smoothing = config.get("label_smoothing", 0.0)
    grad_accum_steps= max(1, int(config.get("grad_accum_steps", 4)))

    # submission options
    normalize_submission = config.get("normalize_submission", True)

    # misc
    train_subset_n = config.get("train_subset_n", 0)  # 0 = usa tutto
    subset_mode    = config.get("subset_mode", "random")
    seed           = config.get("seed", 42)
    submission     = config.get("submission", "submission_supervised_clip.csv")
    device         = "cuda" if torch.cuda.is_available() else "cpu"
    verbose        = config.get("verbose", True)

    set_seed(seed)

    # ---- Load ----
    tr = np.load(train_npz, allow_pickle=True)
    te = np.load(test_npz, allow_pickle=True)

    cap_emb_all = tr[a_key]          # (Nc, d_text)
    img_emb_all = tr[b_key]          # (Ni, d_img)
    labels_raw  = tr["captions/label"]
    cap2img     = labels_to_indices(labels_raw, tr)  # (Nc,)

    # Build pairs
    if aggregate_by_image:
        X_all, Y_all = build_image_level_pairs(cap_emb_all, img_emb_all, cap2img, stat=aggregate_stat)  # (Ni, d_text), (Ni, d_img)
    else:
        X_all = cap_emb_all
        Y_all = img_emb_all[cap2img]  # (Nc, d_img)

    # Subset opzionale
    N = X_all.shape[0]
    if train_subset_n > 0 and train_subset_n < N:
        idx = np.arange(N) if subset_mode=="first" else np.random.choice(N, size=train_subset_n, replace=False)
        X_all = X_all[idx]
        Y_all = Y_all[idx]
        N = X_all.shape[0]

    # Standard scaling (fit su train completo, poi val split)
    mean_A, std_A = standard_scaler_fit(X_all)
    mean_B, std_B = standard_scaler_fit(Y_all)
    Xs = standard_scaler_apply(X_all, mean_A, std_A)
    Ys = standard_scaler_apply(Y_all, mean_B, std_B)

    # PCA opzionale (separata per A e B)
    if use_pca:
        k = min(pca_dim, Xs.shape[1], Ys.shape[1])
        muA, WA = fit_pca_np(Xs, k); Xs = apply_pca_np(Xs, muA, WA)
        muB, WB = fit_pca_np(Ys, k); Ys = apply_pca_np(Ys, muB, WB)
        d_in, d_out = k, k
    else:
        d_in, d_out = Xs.shape[1], Ys.shape[1]
        muA = WA = muB = WB = None  # per chiarezza

    # Train/val split (shuffle)
    n_val = max(1, int(N * val_ratio))
    perm = np.random.permutation(N)
    val_idx = perm[:n_val]; tr_idx = perm[n_val:]
    Xtr, Ytr = Xs[tr_idx], Ys[tr_idx]
    Xval, Yval = Xs[val_idx], Ys[val_idx]

    # Procrustes init (sullo spazio pre-processato)
    R_init = orthogonal_procrustes_np(Xtr, Ytr)

    # Build model
    model = Translator(d_in, d_out, kind=model_kind, hidden=hidden, dropout=dropout).to(device)

    # init pesi con Procrustes per layer lineare/affine
    with torch.no_grad():
        if model_kind in ("linear", "affine"):
            W = torch.from_numpy(R_init.T).float().to(device)  # Linear usa W^T internamente
            model.net.weight.copy_(W)
            if hasattr(model.net, "bias") and model.net.bias is not None:
                model.net.bias.zero_()
        elif model_kind == "mlp":
            first = model.net[0]
            last  = model.net[-1]
            nn.init.xavier_uniform_(first.weight); nn.init.zeros_(first.bias)
            nn.init.zeros_(last.bias)

    # DataLoaders
    Xtr_t = torch.from_numpy(Xtr).float()
    Ytr_t = torch.from_numpy(Ytr).float()
    Xval_t = torch.from_numpy(Xval).float()
    Yval_t = torch.from_numpy(Yval).float()
    train_loader = DataLoader(TensorDataset(Xtr_t, Ytr_t), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader   = DataLoader(TensorDataset(Xval_t, Yval_t), batch_size=batch_size, shuffle=False, drop_last=False)

    # CLIP temperature head
    temp_head = ClipContrastiveHead().to(device) if use_clip_loss else None

    # Optim: no weight decay su bias e logit_scale
    no_wd, wd = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: 
            continue
        if p.ndim == 1 or n.endswith(".bias"):
            no_wd.append(p)
        else:
            wd.append(p)
    if use_clip_loss:
        no_wd.append(temp_head.logit_scale)

    opt = torch.optim.AdamW(
        [
            {"params": wd, "weight_decay": weight_decay, "lr": lr},
            {"params": no_wd, "weight_decay": 0.0, "lr": lr},
        ]
    )

    # Train loop con early stopping su val loss
    best_val = float("inf")
    best_state = None
    best_temp = None
    patience = 0

    for ep in range(1, epochs+1):
        tr_loss = train_epoch(
            model, train_loader, opt, device,
            use_clip_loss=use_clip_loss, temp_head=temp_head,
            lambda_mse=lambda_mse, lambda_cos=lambda_cos, lambda_ortho=lambda_ortho,
            label_smoothing=label_smoothing, grad_accum_steps=grad_accum_steps
        )
        val_loss = eval_epoch(
            model, val_loader, device,
            use_clip_loss=use_clip_loss, temp_head=temp_head,
            label_smoothing=label_smoothing
        )
        if verbose:
            if use_clip_loss:
                cur_scale = float(temp_head().detach().cpu().item())
                print(f"[Ep {ep:03d}] train={tr_loss:.5f} | val={val_loss:.5f} | logit_scale={cur_scale:.2f}")
            else:
                print(f"[Ep {ep:03d}] train={tr_loss:.5f} | val={val_loss:.5f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if use_clip_loss:
                best_temp = temp_head.logit_scale.detach().cpu().clone()
            patience = 0
        else:
            patience += 1
            if patience >= early_patience:
                if verbose:
                    print(f"[EarlyStop] best val={best_val:.5f} @ epoch {ep - patience}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        if use_clip_loss and best_temp is not None:
            temp_head.logit_scale.data = best_temp.to(temp_head.logit_scale.device)

    # ---- Val cosine (post-proc come test) ----
    model.eval()
    with torch.no_grad():
        Yval_pred_s = model(torch.from_numpy(Xval).float().to(device)).cpu().numpy()

    if use_pca:
        # inverti PCA e poi scaling per tornare nello spazio originale B
        Yval_pred_std = invert_pca_np(Yval_pred_s, muB, WB)
        Yval_gt_std   = invert_pca_np(Yval,        muB, WB)
        Yval_pred = standard_scaler_invert(Yval_pred_std, mean_B, std_B)
        Yval_gt   = standard_scaler_invert(Yval_gt_std,   mean_B, std_B)
    else:
        Yval_pred = standard_scaler_invert(Yval_pred_s, mean_B, std_B)
        Yval_gt   = standard_scaler_invert(Yval,        mean_B, std_B)

    val_cos = cosine_on_arrays(Yval_pred, Yval_gt)
    if verbose:
        print(f"[VAL cosine] {val_cos:.4f}")

    # ---- Predizione sul test ----
    X_test = te[a_key]
    ids    = te[id_key]

    # stessi preproc del train
    X_test_s = standard_scaler_apply(X_test, mean_A, std_A)
    if use_pca:
        X_test_s = apply_pca_np(X_test_s, muA, WA)
    X_test_t = torch.from_numpy(X_test_s).float().to(device)

    with torch.no_grad():
        Y_pred_s = []
        for i in range(0, X_test_t.size(0), batch_size):
            out = model(X_test_t[i:i+batch_size]).cpu().numpy()
            Y_pred_s.append(out)
        Y_pred_s = np.vstack(Y_pred_s)

    # inverti verso spazio B originale
    if use_pca:
        Y_pred_std = invert_pca_np(Y_pred_s, muB, WB)
        Y_pred = standard_scaler_invert(Y_pred_std, mean_B, std_B)
    else:
        Y_pred = standard_scaler_invert(Y_pred_s, mean_B, std_B)

    # Normalizzazione L2 per submission (consigliata se metrica è cosine)
    if normalize_submission:
        Y_out_for_csv = l2_normalize_rows_np(Y_pred)
    else:
        Y_out_for_csv = Y_pred

    # ---- Scrivi submission ----
    with open(submission, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "embedding"])
        for _id, vec in zip(ids, Y_out_for_csv):
            _id_str = str(_id).strip() if not isinstance(_id, bytes) else _id.decode("utf-8", "ignore").strip()
            emb_list = [round(float(x), 8) for x in vec.tolist()]
            emb_json = json.dumps(emb_list, separators=(",", ":"))
            w.writerow([_id_str, emb_json])

    if verbose:
        print(f"[Done] Saved submission -> {submission}")
    return submission

# ----------------- main_from_config -----------------
def main_from_config():
    '''
    Definisce una configurazione di default 
    In questo caso quella del best model 
    '''
    CONFIG = {
        # paths
        "train_npz": "train.npz",
        "test_npz":  "test.clean.npz",
        "a_key": "captions/embeddings",
        "b_key": "images/embeddings",
        "id_key": "captions/ids",

        # data
        "aggregate_by_image": False,     # caption-level per più esempi
        "aggregate_stat": "mean",
        "train_subset_n": 0,             # 0 = 
        "subset_mode": "random",

        # model
        "model_kind": "mlp",          # semplice e forte con contrastivo
        "hidden": 8192,                  # usato solo se mlp
        "dropout": 0.1,                  # orig 0.2

        # pca
        "use_pca": False,                # disattiva per baseline pulita
        "pca_dim": 768,

        # training
        "val_ratio": 0.1,
        "batch_size": 512,
        "epochs": 200,
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "lambda_mse": 0.0,
        "lambda_cos": 0.0,
        "lambda_ortho": 1e-3,            # orig 1e-3
        "early_patience": 15,

        # CLIP loss
        "use_clip_loss": True,
        "label_smoothing": 0.0,
        "grad_accum_steps": 4,           # aumenta i negativi effettivi

        # submission
        "normalize_submission": True,

        # misc
        "submission": "submission_supervised_clip.csv",
        "seed": 42,
        "verbose": True,
    }
    run(CONFIG)

if __name__ == "__main__":
    main_from_config()
