#!/usr/bin/env python3
"""Read-only ROS2 Eye-in-Hand ChArUco collector: image + camera_info + T_base_tool.

Starts without robot TF for board detection; 's' only saves calibrated pairs
when robot pose is available via TF or a manually updated pose file.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from tf2_ros import Buffer, TransformListener


def matrix_from_tf(transform):
    t, q = transform.translation, transform.rotation
    x, y, z, w = float(q.x), float(q.y), float(q.z), float(q.w)
    n = np.linalg.norm([x,y,z,w])
    if n < 1e-8:
        raise ValueError('invalid TF quaternion')
    x,y,z,w = np.array([x,y,z,w]) / n
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ], dtype=np.float64)
    T = np.eye(4)
    T[:3,:3] = R
    T[:3,3] = [t.x,t.y,t.z]
    return T


def as_bgr(msg):
    if msg.encoding not in ('rgb8','bgr8'):
        raise RuntimeError(f'Unsupported RGB encoding: {msg.encoding}')
    # respect row padding via step
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    a = a[:, :msg.width*3].reshape(msg.height,msg.width,3).copy()
    return cv2.cvtColor(a,cv2.COLOR_RGB2BGR) if msg.encoding=='rgb8' else a


def build_charuco_board(dictionary):
    """Create the *same* 5x7 board on OpenCV 4.6 and newer OpenCV."""
    aruco = cv2.aruco
    if hasattr(aruco, 'CharucoBoard_create'):
        # OpenCV <=4.6 contrib Python bindings
        return aruco.CharucoBoard_create(5, 7, 0.030, 0.022, dictionary)
    # OpenCV >=4.7
    return aruco.CharucoBoard((5, 7), 0.030, 0.022, dictionary)


def board_image_points(board, corners, ids):
    """Corresponding metric ChArUco board points and observed corners."""
    if hasattr(board, 'matchImagePoints'):
        obj, imgpts = board.matchImagePoints(corners, ids)
    else:
        # OpenCV 4.6 has getChessboardCorners() but not matchImagePoints().
        full_obj = np.asarray(board.getChessboardCorners(), dtype=np.float64).reshape(-1, 3)
        idx = np.asarray(ids, dtype=np.int64).reshape(-1)
        if np.any(idx < 0) or np.any(idx >= len(full_obj)):
            raise RuntimeError('ChArUco IDs outside board corner table')
        obj = full_obj[idx].reshape(-1, 1, 3)
        imgpts = np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2)
    return (np.ascontiguousarray(obj, dtype=np.float64).reshape(-1, 1, 3),
            np.ascontiguousarray(imgpts, dtype=np.float64).reshape(-1, 1, 2))


def detect_charuco(bgr, dictionary, board, modern_detector, camera_info):
    """Return ChArUco corners and IDs, compatible with OpenCV 4.6+."""
    if modern_detector is not None:
        corners, ids, _, _ = modern_detector.detectBoard(bgr)
        return corners, ids
    # OpenCV 4.6: detect ArUco markers then interpolate chessboard corners.
    aruco = cv2.aruco
    marker_corners, marker_ids, _ = aruco.detectMarkers(bgr, dictionary)
    if marker_ids is None or len(marker_ids) == 0:
        return None, None
    K = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
    D = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
    count, corners, ids = aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, bgr, board,
        cameraMatrix=K, distCoeffs=D)
    if count is None or int(count) == 0:
        return None, None
    return corners, ids


class Collector(Node):
    def __init__(self,args):
        super().__init__('handeye_charuco_collector')
        self.args=args
        self.image=None; self.caminfo=None
        self.create_subscription(Image,args.image_topic,self.on_image,qos_profile_sensor_data)
        self.create_subscription(CameraInfo,args.camera_info_topic,self.on_info,qos_profile_sensor_data)
        self.tf_buffer=Buffer()
        self.tf_listener=TransformListener(self.tf_buffer,self)
        self.dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.board=build_charuco_board(self.dictionary)
        self.detector=(cv2.aruco.CharucoDetector(self.board)
                       if hasattr(cv2.aruco, 'CharucoDetector') else None)
        self.get_logger().info('OpenCV %s ChArUco path: %s' % (
            cv2.__version__, 'modern detector' if self.detector else '4.6 legacy detection'))
        self.out=Path(args.out).expanduser()
        (self.out/'images').mkdir(parents=True,exist_ok=True)
        self.last_detect=0
        self.cache=None
        self.last_pose=None

    def on_image(self,msg): self.image=msg
    def on_info(self,msg): self.caminfo=msg

    def detect(self):
        if self.image is None or self.caminfo is None:
            return None
        if self.image.width!=self.caminfo.width or self.image.height!=self.caminfo.height:
            return None
        bgr=as_bgr(self.image)
        corners, ids = detect_charuco(bgr,self.dictionary,self.board,self.detector,self.caminfo)
        n=0 if ids is None else len(ids)
        annotated=bgr.copy()
        if n:
            cv2.aruco.drawDetectedCornersCharuco(annotated,corners,ids)
        return (annotated,corners,ids,n,self.image,self.caminfo)

    def get_robot_T(self,img):
        if self.args.pose_file:
            p=Path(self.args.pose_file).expanduser()
            if not p.is_file():
                raise RuntimeError(f'Robot pose file missing: {p}')
            payload=json.loads(p.read_text())
            if payload.get('base_frame') != self.args.base_frame or payload.get('tool_frame') != self.args.tool_frame:
                raise ValueError('Robot pose file frame labels do not match CLI')
            T=np.asarray(payload['T_base_tool'],dtype=np.float64)
            if T.shape!=(4,4) or not np.all(np.isfinite(T)):
                raise ValueError('T_base_tool must be a finite 4x4 matrix in meters')
            if not np.allclose(T[3,:],[0,0,0,1]):
                raise ValueError('Bad homogeneous last row')
            if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=0.01):
                raise ValueError('Rotation matrix invalid')
            return T
        stamp=Time.from_msg(img.header.stamp)
        transform=self.tf_buffer.lookup_transform(self.args.base_frame,self.args.tool_frame,stamp,timeout=Duration(seconds=0.25))
        return matrix_from_tf(transform.transform)

    def save(self,det):
        if det is None:
            print('No image/camera_info yet'); return
        annotated,corners,ids,n,img,ci=det
        if n<self.args.min_corners:
            print(f'Only {n} ChArUco corners (need {self.args.min_corners}). Move camera or improve lighting.'); return
        K=np.asarray(ci.k,dtype=np.float64).reshape(3,3)
        D=np.asarray(ci.d,dtype=np.float64).reshape(-1,1)
        obj,imgpts=board_image_points(self.board,corners,ids)
        ok,rvec,tvec=cv2.solvePnP(obj,imgpts,K,D,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            print('solvePnP failed'); return
        R,_=cv2.Rodrigues(rvec)
        T_camera_board=np.eye(4)
        T_camera_board[:3,:3]=R
        T_camera_board[:3,3]=tvec.reshape(3)
        reprojected,_=cv2.projectPoints(obj,rvec,tvec,K,D)
        rmse=float(np.sqrt(np.mean(np.sum((reprojected.reshape(-1,2)-imgpts.reshape(-1,2))**2,axis=1))))
        if rmse>self.args.max_reprojection_px:
            print(f'Reject: reprojection RMSE={rmse:.2f}px > {self.args.max_reprojection_px}px'); return
        try:
            T_base_tool=self.get_robot_T(img)
        except Exception as exc:
            print('Robot pose unavailable. No calibration sample saved. Cause:',str(exc))
            print('Robot must be connected and stopped; publish TF or provide a refreshed --pose-file.')
            return
        if self.last_pose is not None:
            pos=float(np.linalg.norm(T_base_tool[:3,3]-self.last_pose[:3,3]))
            Rdelta=self.last_pose[:3,:3].T@T_base_tool[:3,:3]
            deg=float(np.rad2deg(np.arccos(np.clip((np.trace(Rdelta)-1)/2,-1,1))))
            if pos < 0.005 and deg < 3.0:
                print(f'Reject near-duplicate pose (distance={1000*pos:.1f}mm, rotation={deg:.1f}deg)')
                return
        timestamp=int(img.header.stamp.sec)*1000000000+int(img.header.stamp.nanosec)
        key=f'{timestamp}'
        cv2.imwrite(str(self.out/'images'/f'{key}.png'), as_bgr(img))
        record={
            'stamp_ns':timestamp,'image':f'images/{key}.png',
            'camera_frame':img.header.frame_id,'base_frame':self.args.base_frame,'tool_frame':self.args.tool_frame,
            'K':K.tolist(),'D':D.reshape(-1).tolist(),
            'n_charuco_corners':int(n),'reprojection_rmse_px':rmse,
            'T_base_tool':T_base_tool.tolist(),
            'T_camera_board':T_camera_board.tolist()
        }
        with (self.out/'samples.jsonl').open('a') as f:
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
        self.last_pose=T_base_tool
        print(f'SAVED {key}: corners={n}, reprojection={rmse:.2f}px, total lines in {self.out / "samples.jsonl"}')

    def run_ui(self):
        cv2.namedWindow('Hand-eye (s:save, q:quit)',cv2.WINDOW_NORMAL)
        det=None
        while rclpy.ok():
            rclpy.spin_once(self,timeout_sec=0.04)
            if time.monotonic()-self.last_detect>0.35:
                try: det=self.detect()
                except Exception as exc: print('Detection error:',exc); det=None
                self.last_detect=time.monotonic()
            if det is not None:
                frame=det[0].copy()
                cv2.putText(frame,f'ChArUco corners: {det[3]}  | s:save q:quit', (15,35),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)
                cv2.imshow('Hand-eye (s:save, q:quit)',frame)
            key=cv2.waitKey(1)&0xff
            if key==ord('q'): break
            if key==ord('s'): self.save(det)
        cv2.destroyAllWindows()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='calibration/samples')
    p.add_argument('--image-topic',default='/camera/camera/color/image_raw')
    p.add_argument('--camera-info-topic',default='/camera/camera/color/camera_info')
    p.add_argument('--base-frame',default='base_link')
    p.add_argument('--tool-frame',required=True,help='Exact moving tool/TCP frame used by robot TF (not guessed)')
    p.add_argument('--pose-file',default='',help='Optional JSON file updated by robot interface for EACH stopped pose; uses matrix in meters')
    p.add_argument('--min-corners',type=int,default=10)
    p.add_argument('--max-reprojection-px',type=float,default=2.5)
    args=p.parse_args()
    rclpy.init()
    node=Collector(args)
    print('No robot motion commands are sent. Robot MUST be stationary when pressing s.')
    try: node.run_ui()
    finally: node.destroy_node(); rclpy.shutdown()

if __name__=='__main__': main()
