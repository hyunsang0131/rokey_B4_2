"""녹화한 손동작 영상을 하나씩 보면서 잘못 찍은 것을 빼는 도구 (ROS 불필요).

  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/review_clips.py <동작> [<동작> ...]
  예) python3 .../review_clips.py point3 clear

키: d = 빼기 (영상 mp4 + 학습용 npz 를 ~/data/assist_arm/trash/<동작>/ 으로 옮김, 지우지 않음)
    space/n = 다음,  b = 이전,  r = 다시 재생,  q/Esc = 종료
되돌리기: trash/<동작>/ 의 파일을 원래 폴더(clips/<동작>/, gestures/<동작>/)로 다시 옮기면 됨.
(snap 으로 설치한 VLC 는 /data 아래 파일을 못 열어서 만든 도구)
"""
import argparse
import glob
import os
import shutil

import cv2

ROOT = os.path.expanduser('~/data/assist_arm')


def move_out(label, stem):
    dst = os.path.join(ROOT, 'trash', label)
    os.makedirs(dst, exist_ok=True)
    for sub, ext in (('clips', '.mp4'), ('gestures', '.npz')):
        src = os.path.join(ROOT, sub, label, stem + ext)
        if os.path.exists(src):
            shutil.move(src, os.path.join(dst, stem + ext))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', nargs='+')
    ap.add_argument('--speed', type=float, default=1.0, help='재생 속도 배수')
    a = ap.parse_args()
    cv2.namedWindow('review_clips', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('review_clips', 1280, 720)
    cv2.setWindowProperty('review_clips', cv2.WND_PROP_TOPMOST, 1)
    for label in a.labels:
        files = sorted(glob.glob(os.path.join(ROOT, 'clips', label, '*.mp4')))
        i, removed = 0, 0
        while 0 <= i < len(files):
            path = files[i]
            stem = os.path.splitext(os.path.basename(path))[0]
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
            frames = []
            ok, f = cap.read()
            while ok:
                frames.append(f)
                ok, f = cap.read()
            cap.release()
            key = None
            while key is None:
                for j, f in enumerate(frames):
                    v = f.copy()
                    H = v.shape[0]
                    cv2.rectangle(v, (0, 0), (v.shape[1], 60), (0, 0, 0), -1)
                    cv2.rectangle(v, (0, H - 55), (v.shape[1], H), (0, 0, 0), -1)
                    cv2.putText(v, f'{label}  {i + 1} / {len(files)}', (15, 45), 0, 1.4, (0, 255, 255), 3)
                    cv2.putText(v, 'd=REMOVE   space=next   b=back   r=replay   q=quit', (15, H - 18),
                                0, 1.0, (0, 255, 0), 2)
                    cv2.imshow('review_clips', v)
                    k = cv2.waitKey(max(1, int(1000 / fps / a.speed))) & 0xFF
                    if k in (ord('d'), ord(' '), ord('n'), ord('b'), ord('q'), 27):
                        key = k
                        break
                    if k == ord('r'):
                        break
                else:
                    k = cv2.waitKey(0) & 0xFF        # 끝까지 재생 → 키 기다림 (r 이면 다시 재생)
                    if k != ord('r'):
                        key = k
            if key in (ord('q'), 27):
                cv2.destroyAllWindows()
                print(f'{label}: {removed}개 뺌')
                return
            if key == ord('d'):
                move_out(label, stem)
                files.pop(i)
                removed += 1
                print('뺌:', stem)
            elif key == ord('b'):
                i = max(0, i - 1)
            else:
                i += 1
        print(f'{label}: {removed}개 뺌 (남은 {len(files)}개)')
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
