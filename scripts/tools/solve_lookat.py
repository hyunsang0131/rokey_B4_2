"""[ws_dsr 셸, TCP 174] 카메라를 위치 P 에 두고 목표점 T 를 바라보게(광축=T−P) 하는 관절 자세.
  python3 solve_lookat.py tx ty tz  px py pz [px py pz ...]
광축 둘레 회전(roll)을 돌려 IK(관절 한계, 10≤|J5|≤130) 되는 것 중 6축·1축이 작은 것."""
import sys
import numpy as np, rclpy
from scipy.spatial.transform import Rotation
from dsr_msgs2.srv import Fkin, Ikin
PRE = '/dsr01/dsr_controller2/motion/'
T = np.load('/home/lee/data/integ_1130/repo/src/cobot2/assist_arm/config/T_gripper2camera_tcp174.npy')
if np.abs(T[:3, 3]).max() < 1.0:
    T[:3, 3] *= 1000.0
a = [float(v) for v in sys.argv[1:]]
tgt = np.array(a[:3]); cams = [np.array(a[i:i + 3]) for i in range(3, len(a), 3)]
rclpy.init(); n = rclpy.create_node('solve_lookat'); ik = n.create_client(Ikin, PRE + 'ikin'); fk = n.create_client(Fkin, PRE + 'fkin'); ik.wait_for_service(10)
def call(c, r):
    f = c.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=3.0); return f.result()
for P in cams:
    z = tgt - P; z /= np.linalg.norm(z)
    x0 = np.cross([0, 0, 1.0], z); x0 = x0 / np.linalg.norm(x0) if np.linalg.norm(x0) > 1e-6 else np.array([1.0, 0, 0])
    best = None
    for roll in np.arange(-180, 180, 15.0):
        x = Rotation.from_rotvec(np.radians(roll) * z).apply(x0); y = np.cross(z, x)
        Tc = np.eye(4); Tc[:3, :3] = np.c_[x, y, z]; Tc[:3, 3] = P
        Tt = Tc @ np.linalg.inv(T)
        pose = [*Tt[:3, 3], *Rotation.from_matrix(Tt[:3, :3]).as_euler('ZYZ', degrees=True)]
        for s in (2, 3, 0, 1):
            r = call(ik, Ikin.Request(pos=[float(v) for v in pose], sol_space=s, ref=0))
            if r is None or not r.success: continue
            q = np.array(r.conv_posj); f = call(fk, Fkin.Request(pos=q.tolist(), ref=0))
            if f is None or np.linalg.norm(np.array(f.conv_posx[:3]) - Tt[:3, 3]) > 1.0: continue
            if np.any(np.abs(q) > [360, 360, 150, 360, 360, 360]) or not 10 <= abs(q[4]) <= 130: continue
            cost = abs(q[5]) + 0.3 * abs(q[3]) + (0 if s == 2 else 100)
            if best is None or cost < best[0]: best = (cost, roll, s, q, pose)
    tilt = np.degrees(np.arccos(-z[2]))
    if best is None: print(f'P {P.tolist()} 기울기 {tilt:.0f}°: NONE'); continue
    c, roll, s, q, pose = best
    print(f'P {P.tolist()} 기울기 {tilt:.0f}° roll {roll:.0f} sol {s} tcp {np.round(pose, 1).tolist()}')
    print('  joints:', np.round(q, 1).tolist())
