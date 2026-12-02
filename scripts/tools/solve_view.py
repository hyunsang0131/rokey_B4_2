"""[ws_dsr 셸 + 에뮬레이터 TCP 174] 카메라가 (x, y, 면 z) 를 높이 H 에서 수직으로 내려다보는 관절 자세 찾기.
  python3 solve_view.py x y surface_z H [yaw 후보...]
손눈 행렬 T_gripper2camera_tcp174.npy. 카메라 광축(z) = 베이스 −Z. yaw 를 돌려 IK 해(관절 한계, |J5|≥10, J5 ≤ 130) 중
6축이 0 에 가까운 것. 출력: yaml 한 줄 (관절)."""
import sys
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from dsr_msgs2.srv import Fkin, Ikin

PRE = '/dsr01/dsr_controller2/motion/'
T = np.load('/home/lee/data/integ_1130/repo/src/cobot2/assist_arm/config/T_gripper2camera_tcp174.npy')
if np.abs(T[:3, 3]).max() < 1.0:
    T[:3, 3] *= 1000.0
x, y, sz, H = map(float, sys.argv[1:5])
rclpy.init(); n = rclpy.create_node('solve_view')
ik = n.create_client(Ikin, PRE + 'ikin'); fk = n.create_client(Fkin, PRE + 'fkin'); ik.wait_for_service(10.0)


def call(cli, req):
    f = cli.call_async(req); rclpy.spin_until_future_complete(n, f, timeout_sec=3.0); return f.result()


best = None
YAWS = [float(v) for v in sys.argv[5:]] or list(np.arange(-180, 180, 10.0))
for yaw in YAWS:
    Rc = Rotation.from_euler('ZYX', [yaw, 0, 180], degrees=True).as_matrix()   # 광축 아래
    Tc = np.eye(4); Tc[:3, :3] = Rc; Tc[:3, 3] = [x, y, sz + H]
    Tt = Tc @ np.linalg.inv(T)
    ori = Rotation.from_matrix(Tt[:3, :3]).as_euler('ZYZ', degrees=True)
    pose = [*Tt[:3, 3], *ori]
    for s in range(8):
        r = call(ik, Ikin.Request(pos=[float(v) for v in pose], sol_space=s, ref=0))
        if r is None or not r.success:
            continue
        q = np.array(r.conv_posj)
        f = call(fk, Fkin.Request(pos=q.tolist(), ref=0))
        if f is None or np.linalg.norm(np.array(f.conv_posx[:3]) - Tt[:3, 3]) > 1.0:
            continue
        if np.any(np.abs(q) > [360, 360, 150, 360, 360, 360]) or not 10 <= abs(q[4]) <= 130:
            continue
        cost = abs(q[5]) + 0.3 * abs(q[0]) + (0 if s == 2 else 50)
        if best is None or cost < best[0]:
            best = (cost, yaw, s, q, pose)
if best is None:
    print('NONE'); sys.exit(1)
c, yaw, s, q, pose = best
print(f'yaw {yaw:.0f} sol {s} tcp {np.round(pose, 1).tolist()}')
print('joints:', np.round(q, 1).tolist())
