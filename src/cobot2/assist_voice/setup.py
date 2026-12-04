import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'assist_voice'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'tts'), glob('resource/tts/*.wav')),   # 12-04: 대답 음성 (Edge TTS 로 미리 만든 wav)
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rokey',
    maintainer_email='rokey@todo.todo',
    description='Voice (auxiliary): table_full_setup / table_full_clear via the same /assist/request path as gestures',
    license='TODO',
    entry_points={'console_scripts': [
        'voice_gate = assist_voice.voice_gate:main',
        'voice_bridge = assist_voice.voice_bridge:main',
    ]},
)
