# assist_world (world_bridge 노드 + world_state.db) 컨테이너 이미지
# 베이스: 노트북에 이미 받아 둔 ROS 2 Jazzy 이미지 (yolo-detection 과 같은 베이스, 새로 받지 않음)
FROM ros:jazzy-ros-base-noble

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# 노트북 ROS 스택과 같은 DDS(CycloneDDS) 를 컨테이너 안에만 설치. 호스트에는 아무것도 설치하지 않음
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-rmw-cyclonedds-cpp python3-yaml python3-numpy python3-pytest sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# 코드만 이미지에 굽는다 (DB 파일·설정은 실행할 때 호스트에서 연결)
COPY src /ws/src
RUN source /opt/ros/jazzy/setup.bash && cd /ws \
    && colcon build --packages-select assist_arm assist_world \
    && rm -rf build log

# --user 로 호스트 사용자(uid) 그대로 실행하므로 누구나 쓸 수 있는 HOME 을 만든다
RUN mkdir -p /home/ros && chmod 1777 /home/ros
ENV HOME=/home/ros \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    PYTHONDONTWRITEBYTECODE=1

COPY entrypoint.sh /entrypoint.sh
RUN chmod 755 /entrypoint.sh
WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bridge"]
