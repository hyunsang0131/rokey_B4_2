import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'assist_conductor'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rokey',
    maintainer_email='rokey@todo.todo',
    description='Conductor: routes requests to the gesture stack or the RL stack by phase, switches RealSense profile',
    license='TODO',
    entry_points={'console_scripts': [
        'conductor = assist_conductor.conductor:main',
    ]},
)
