#!/usr/bin/env python3
"""Solve eye-in-hand from *25mm chessboard* samples, with board-consistency checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2


def ang_deg(a,b):
    d=a[:3,:3].T@b[:3,:3]
    return float(np.rad2deg(np.arccos(np.clip((np.trace(d)-1)/2,-1,1))))


def metrics(rows, Ttc):
    Tboard=[a@Ttc@b for a,b in rows]
    t=np.array([T[:3,3] for T in Tboard])
    center=np.median(t,axis=0)
    errors_mm=np.linalg.norm(t-center,axis=1)*1000
    # rotation dispersion around the medoid reference
    per=[sum(ang_deg(a,b) for b in Tboard) for a in Tboard]
    ref=Tboard[int(np.argmin(per))]
    re=[ang_deg(ref,x) for x in Tboard]
    return {'translation_rmse_mm':float(np.sqrt(np.mean(errors_mm**2))),
            'translation_max_mm':float(np.max(errors_mm)),
            'rotation_median_deg':float(np.median(re)),
            'rotation_max_deg':float(np.max(re))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--samples',required=True,help='Folder containing samples.jsonl or path to file')
    p.add_argument('--output',default='handeye_result.json')
    args=p.parse_args()
    path=Path(args.samples).expanduser()
    if path.is_dir():path=path/'samples.jsonl'
    data=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(data)<12:raise ValueError('Require at least 12 varied robot poses (recommend 20-30)')
    # Do not silently mix 25mm chessboard, 30mm Charuco, or different grid sizes.
    for i, row in enumerate(data, 1):
        if row.get('board_type') != 'chessboard':
            raise ValueError(f'Sample {i}: not a chessboard record; use the chessboard collector and a new --out directory')
    board_keys = ('board_type', 'squares_x', 'squares_y', 'inner_corners_x',
                  'inner_corners_y', 'square_size_m')
    boards = {tuple(row[k] for k in board_keys) for row in data}
    if len(boards) != 1:
        raise ValueError(f'Mixed checkerboard configurations in samples: {boards}')
    board_config = {k: data[0][k] for k in board_keys}
    if not 0.024 <= board_config['square_size_m'] <= 0.026:
        print('WARNING: square size is not 25mm; check your physical print. Used: %.2fmm' %
              (board_config['square_size_m'] * 1000))

    frames={(r['base_frame'],r['tool_frame'],r['camera_frame']) for r in data}
    if len(frames)!=1: raise ValueError(f'Frame names disagree across samples: {frames}')
    rows=[]
    for i,r in enumerate(data):
        a=np.asarray(r['T_base_tool'],dtype=np.float64)
        b=np.asarray(r['T_camera_board'],dtype=np.float64)
        if a.shape!=(4,4) or b.shape!=(4,4):raise ValueError(f'Malformed matrix sample #{i}')
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(f'Non-finite sample #{i}')
        rows.append((a,b))
    rng=np.random.default_rng(42)
    idx=rng.permutation(len(rows))
    n_test=max(4,round(len(rows)*0.2))
    train=[rows[i] for i in idx[n_test:]]
    holdout=[rows[i] for i in idx[:n_test]]
    methods={'PARK':cv2.CALIB_HAND_EYE_PARK,'TSAI':cv2.CALIB_HAND_EYE_TSAI,
             'HORAUD':cv2.CALIB_HAND_EYE_HORAUD}
    results=[]
    for name,method in methods.items():
        try:
            R,t=cv2.calibrateHandEye(
                [a[:3,:3] for a,b in train],[a[:3,3].reshape(3,1) for a,b in train],
                [b[:3,:3] for a,b in train],[b[:3,3].reshape(3,1) for a,b in train],method=method)
            T=np.eye(4);T[:3,:3]=R;T[:3,3]=np.asarray(t).reshape(3)
            if not np.isfinite(T).all() or np.linalg.norm(T[:3,3])>2.0:
                print(f'{name} rejected as non-finite or implausible translation');continue
            trainm=metrics(train,T);validm=metrics(holdout,T)
            results.append((validm['translation_rmse_mm'],name,T,trainm,validm))
            print(f'{name}: train={trainm["translation_rmse_mm"]:.2f}mm, '
                  f'held-out={validm["translation_rmse_mm"]:.2f}mm, '
                  f'holdout rot max={validm["rotation_max_deg"]:.2f}deg')
        except cv2.error as exc: print(f'{name}: {exc}')
    if not results:raise RuntimeError('All calibration methods failed; check pose directions, units and orientation diversity')
    results.sort(key=lambda x:x[0])
    _,method,T,trainm,validm=results[0]
    base,tool,cam=next(iter(frames))
    result={
        'method':method,'base_frame':base,'tool_frame':tool,'camera_frame':cam,
        'calibration_target':board_config,
        'transform':'T_tool_camera; maps points in camera optical frame into the matching tool frame',
        'T_tool_camera_optical':T.tolist(),
        'train_count':len(train),'holdout_count':len(holdout),
        'train_fixed_board_repeatability':trainm,'holdout_fixed_board_repeatability':validm,
        'warning':'Preliminary estimate. Verify actual BASE coordinate against independent measured reference points before robot motion.'
    }
    Path(args.output).write_text(json.dumps(result,indent=2))
    print('\nT_tool_camera_optical =\n',T,'\nSaved',args.output)
    print('Held-out fixed-board repeatability is NOT absolute BASE accuracy. Must independently verify.')
    print('Check checkerboard corner ordering: symmetric chessboards can exhibit 180-degree pose flips.')

if __name__=='__main__':main()
