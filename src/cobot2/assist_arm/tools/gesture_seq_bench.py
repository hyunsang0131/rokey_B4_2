"""손동작 모션 모델 '정확도 우선' 비교 학습 (Colab 노트북 colab_gesture_seq_bench.ipynb 가 이 파일을 실행).

  GRU / TCN(1D-CNN) / Transformer × 설정 12가지(크기·드롭아웃·학습률)를 5-fold 교차검증으로 비교 →
  평균 macro-F1 상위 5개를 전체 데이터로 시드 2개씩 다시 학습해 앙상블(10개)(확률 평균) → ONNX 하나로 내보내기 (gesture_node 가 그대로 읽음).

  - 누수 방지: 같은 녹화(원본·좌우반전·증강)는 항상 같은 fold. 사람이 2명 이상이면 사람 단위로도 나눠 평가 가능(--by_person)
  - 증강은 학습 fold 에만 (검증은 원본 그대로)
  - 입력 정규화(평균·표준편차)를 모델 안에 넣어서 ONNX 만 있으면 됨
  - 결과: <BASE>/<OUT>.onnx, <OUT>_labels.json, bench_report.json (설정별 점수, 동작별 F1, 혼동행렬)

로컬 시험: python3 gesture_seq_bench.py --base <assist_arm 폴더> --quick
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------- 모델
class Norm(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        return (x - self.mean) / self.std


class GRUNet(nn.Module):
    def __init__(self, F, C, hidden=128, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(F, hidden), nn.GELU(), nn.Dropout(dropout))
        self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Dropout(dropout), nn.Linear(4 * hidden, C))

    def forward(self, x):
        h, _ = self.rnn(self.inp(x))
        return self.head(torch.cat([h[:, -1], h.mean(dim=1)], dim=1))


class TCNBlock(nn.Module):
    def __init__(self, ch, dil, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil), nn.BatchNorm1d(ch), nn.GELU(),
                                 nn.Dropout(dropout), nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil),
                                 nn.BatchNorm1d(ch))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class TCNNet(nn.Module):
    def __init__(self, F, C, hidden=128, dropout=0.2):
        super().__init__()
        self.inp = nn.Conv1d(F, hidden, 1)
        self.blocks = nn.Sequential(*[TCNBlock(hidden, d, dropout) for d in (1, 2, 4, 8)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, C))

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


class TransformerNet(nn.Module):
    def __init__(self, F, C, hidden=128, dropout=0.2, T=30):
        super().__init__()
        self.inp = nn.Linear(F, hidden)
        self.pos = nn.Parameter(torch.zeros(1, T, hidden))
        layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout, batch_first=True, activation='gelu',
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, C))

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos[:, :x.shape[1]])
        return self.head(h.mean(dim=1))


ARCHS = {'gru': GRUNet, 'tcn': TCNNet, 'transformer': TransformerNet}


class Wrapped(nn.Module):
    """정규화 + 모델(들) + softmax 평균 → ONNX 하나"""

    def __init__(self, norm, models):
        super().__init__()
        self.norm = norm
        self.models = nn.ModuleList(models)

    def forward(self, x):
        x = self.norm(x)
        return torch.stack([torch.softmax(m(x), dim=1) for m in self.models]).mean(dim=0)


# ---------------------------------------------------------------------------------------------- 학습
def jitter(xb, rng_t):
    """배치 증강 (시간 축): 시작 시점 ±4프레임, 프레임 10% 지우기(손 놓침 흉내), 작은 노이즈"""
    shift = int(torch.randint(-4, 5, (1,), generator=rng_t))
    xb = torch.roll(xb, shift, dims=1)
    drop = (torch.rand(xb.shape[:2], generator=rng_t) < 0.1).to(xb.device)
    xb = xb.masked_fill(drop[..., None], 0.0)
    return xb + 0.01 * torch.randn(xb.shape, generator=rng_t).to(xb.device)


def train_one(arch, cfg, Xtr, ytr, Xva, yva, C, dev, epochs, seed=0, fixed_epochs=None):
    torch.manual_seed(seed)
    rng_t = torch.Generator().manual_seed(seed)
    mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    std = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-3
    norm = Norm(mean, std)
    model = ARCHS[arch](Xtr.shape[-1], C, cfg['hidden'], cfg['dropout']).to(dev)
    cnt = np.bincount(ytr, minlength=C).astype(np.float32)
    w = torch.tensor(cnt.sum() / np.maximum(cnt, 1) / C, dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    n_ep = fixed_epochs or epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=n_ep * max(1, -(-len(Xtr) // 128)))
    xt = norm(torch.tensor(Xtr)).to(dev)
    yt = torch.tensor(ytr).to(dev)
    xv = norm(torch.tensor(Xva)).to(dev) if Xva is not None else None
    best = (-1.0, 0, None)
    patience, bad = 25, 0
    for ep in range(n_ep):
        model.train()
        perm = torch.randperm(len(xt), generator=rng_t).to(dev)
        for i in range(0, len(xt), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            lossf(model(jitter(xt[idx], rng_t)), yt[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if xv is None:
            continue
        model.eval()
        with torch.no_grad():
            pv = model(xv).argmax(1).cpu().numpy()
        f1 = f1_score(yva, pv, average='macro')
        if f1 > best[0]:
            best, bad = (f1, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best[2] is not None:
        model.load_state_dict(best[2])
    return model.cpu().eval(), norm, best[0], best[1]


def predict_proba(model, norm, X):
    with torch.no_grad():
        return torch.softmax(model(norm(torch.tensor(X))), dim=1).numpy()


# ---------------------------------------------------------------------------------------------- 메인
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='/content/drive/MyDrive/assist_arm')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--augment', type=int, default=8, help='학습 녹화 1개당 증강 수')
    ap.add_argument('--epochs', type=int, default=200, help='최대 에폭 (검증 F1 이 25에폭 동안 안 오르면 멈춤)')
    ap.add_argument('--top', type=int, default=5, help='앙상블에 넣을 상위 설정 수')
    ap.add_argument('--seeds', type=int, default=2, help='최종 학습에서 설정마다 시드 몇 개 (앙상블 크기 = top × seeds)')
    ap.add_argument('--archs', nargs='*', default=list(ARCHS))
    ap.add_argument('--by_person', action='store_true', help='사람 단위로 fold 나누기 (2명 이상일 때)')
    ap.add_argument('--quick', action='store_true', help='로컬 동작 확인용 (2 fold, 짧게)')
    a = ap.parse_args(argv)
    sys.path.insert(0, a.base)
    sys.path.insert(0, HERE)
    from gesture_dataset import SEQ_LEN, auto_version, load_samples, sequence_dataset

    if a.quick:
        a.folds, a.augment, a.epochs = 2, 1, 4
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    samples = load_samples(os.path.join(a.base, 'gestures'))
    if not samples:
        sys.exit('gestures/ 에 녹화가 없음')
    fv = auto_version(samples)
    out_name = 'gesture_seq_rs' if fv >= 3 else 'gesture_seq'
    labels = sorted({s['label'] for s in samples})
    if 'idle' in labels:
        labels = ['idle'] + [lab for lab in labels if lab != 'idle']
    C = len(labels)
    print(f'장치 {dev}, 녹화 {len(samples)}개, 특징 v{fv} → {out_name}, 동작 {C}개: {labels}')

    t0 = time.time()
    raw, aug = [], []          # 녹화별: 원본(검증용) / 원본+반전+증강(학습용)
    for i, s in enumerate(samples):
        X0, _, _, _ = sequence_dataset([s], SEQ_LEN, mirror=False, augment=0, version=fv, seed=i)
        Xa, _, _, _ = sequence_dataset([s], SEQ_LEN, mirror=True, augment=a.augment, version=fv, seed=i)
        raw.append(X0[0])
        aug.append(Xa)
    raw = np.stack(raw)
    y = np.array([labels.index(s['label']) for s in samples])
    persons = np.array([s['person'] for s in samples])
    print(f'특징 계산 {time.time() - t0:.0f}초, 입력 {raw.shape}')

    if a.by_person and len(set(persons)) >= 2:
        splits = list(GroupKFold(n_splits=min(a.folds, len(set(persons)))).split(raw, y, persons))
    else:
        splits = list(StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=0)
                      .split(raw, y, np.arange(len(y))))
    grid = [{'hidden': h, 'dropout': d, 'lr': lr}
            for h, d, lr in itertools.product((64, 128, 192), (0.1, 0.3), (1e-3, 3e-3))]   # 모델당 12개
    if a.quick:
        grid = grid[:4]
    print(f'설정 {len(a.archs) * len(grid)}개 × {len(splits)} fold = 학습 {len(a.archs) * len(grid) * len(splits)}번')
    # 이어하기: 설정 하나 끝날 때마다 <BASE>/bench_progress/ 에 저장 → 끊겨서 다시 실행하면 끝난 설정은 건너뜀
    # (데이터·fold·증강이 바뀌면 키가 달라져서 새로 함)
    key = f"n{len(y)}_c{C}_f{len(splits)}_a{a.augment}_e{a.epochs}_bp{int(a.by_person)}_v{fv}"
    prog = os.path.join(a.base, 'bench_progress', key)
    os.makedirs(prog, exist_ok=True)
    results = []
    for arch in a.archs:
        for cfg in grid:
            ck = os.path.join(prog, f"{arch}_h{cfg['hidden']}_d{cfg['dropout']}_lr{cfg['lr']}.npz")
            if os.path.exists(ck):
                d = np.load(ck, allow_pickle=False)
                r = json.loads(str(d['meta']))
                r['oof'] = d['oof']
                results.append(r)
                print(f"{arch:11s} h={cfg['hidden']:3d} drop={cfg['dropout']} lr={cfg['lr']} → (저장된 결과) "
                      f"macro-F1 {r['f1_mean']:.3f}")
                continue
            f1s, eps, oof = [], [], np.zeros((len(y), C), np.float32)
            t1 = time.time()
            for tr, va in splits:
                Xtr = np.concatenate([aug[i] for i in tr])
                ytr = np.concatenate([[y[i]] * len(aug[i]) for i in tr])
                m, nm, f1, ep = train_one(arch, cfg, Xtr, ytr, raw[va], y[va], C, dev, a.epochs)
                oof[va] = predict_proba(m, nm, raw[va])
                f1s.append(f1)
                eps.append(ep)
            r = {'arch': arch, **cfg, 'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s)),
                 'acc': float((oof.argmax(1) == y).mean()), 'epochs': int(np.mean(eps)), 'oof': oof}
            results.append(r)
            meta = json.dumps({k: v for k, v in r.items() if k != 'oof'})
            np.savez(ck + '.tmp.npz', oof=oof, meta=np.array(meta))
            os.replace(ck + '.tmp.npz', ck)
            print(f"{arch:11s} h={cfg['hidden']:3d} drop={cfg['dropout']} lr={cfg['lr']} → macro-F1 {r['f1_mean']:.3f}±{r['f1_std']:.3f}"
                  f" acc {r['acc']:.3f} ({time.time() - t1:.0f}초)")

    results.sort(key=lambda r: -r['f1_mean'])
    top = results[:a.top]
    ens_oof = np.mean([r['oof'] for r in top], axis=0).argmax(1)
    ens_f1 = f1_score(y, ens_oof, average='macro')
    print('\n상위:', [(r['arch'], r['hidden'], r['dropout'], round(r['f1_mean'], 3)) for r in top])
    print(f'앙상블(교차검증) macro-F1 {ens_f1:.3f}, 정확도 {(ens_oof == y).mean():.3f}')
    per = f1_score(y, ens_oof, average=None, labels=range(C))
    for lab, f in sorted(zip(labels, per), key=lambda t: t[1]):
        print(f'  {lab:11s} F1 {f:.3f}')
    cm = confusion_matrix(y, ens_oof, labels=range(C))
    print('혼동행렬 (행=정답, 열=예측)', labels)
    print(cm)

    print('\n전체 데이터로 최종 학습...')
    Xall = np.concatenate(aug)
    yall = np.concatenate([[y[i]] * len(aug[i]) for i in range(len(y))])
    models, norm = [], None
    for k, r in enumerate(top):
        cfg = {kk: r[kk] for kk in ('hidden', 'dropout', 'lr')}
        for sd in range(a.seeds):
            m, nm, _, _ = train_one(r['arch'], cfg, Xall, yall, None, None, C, dev, a.epochs,
                                    seed=100 * k + sd, fixed_epochs=max(10, int(r['epochs'] * 1.1)))
            models.append(m)
            norm = norm or nm
    print(f'앙상블 모델 {len(models)}개')
    wrapped = Wrapped(norm, models).eval()
    onnx_path = os.path.join(a.base, out_name + '.onnx')
    torch.onnx.export(wrapped, torch.zeros(1, SEQ_LEN, raw.shape[-1]), onnx_path, input_names=['seq'],
                      output_names=['prob'], dynamic_axes={'seq': {0: 'n'}, 'prob': {0: 'n'}}, opset_version=17,
                      dynamo=False)
    with open(os.path.join(a.base, out_name + '_labels.json'), 'w') as f:
        json.dump({'labels': labels, 'feature_version': fv,
                   'ensemble': [(r['arch'], r['hidden'], r['dropout']) for r in top], 'cv_macro_f1': ens_f1}, f)
    rep = {'labels': labels, 'ensemble_cv_macro_f1': ens_f1, 'per_label_f1': dict(zip(labels, map(float, per))),
           'confusion': cm.tolist(), 'configs': [{k: v for k, v in r.items() if k != 'oof'} for r in results]}
    with open(os.path.join(a.base, 'bench_report.json'), 'w') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    p = sess.run(None, {'seq': raw[:4]})[0]
    agree = (p.argmax(1) == predict_proba(models[0], norm, raw[:4]).argmax(1)).mean()
    print(f'\n저장: {onnx_path}, {out_name}_labels.json, bench_report.json (ONNX 확인 {p.shape}, 일치 {agree:.2f})')
    print(f'→ 이 두 파일을 노트북 ~/data/assist_arm/models/ 에 넣고 intent_node 재시작. 총 {time.time() - t0:.0f}초')


if __name__ == '__main__':
    main()
