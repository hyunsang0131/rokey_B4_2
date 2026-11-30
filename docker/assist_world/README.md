# assist_world DB 컨테이너 (assist-world-db)

형님 물체 위치 DB 노드(`world_bridge`)를 **도커 컨테이너 안에서** 돌리는 묶음입니다.
DB 파일(`world_state.db`)은 컨테이너 밖, 노트북의 `~/data/assist_arm/` 에 그대로 남습니다.

---

## 1. 기본 개념 (짧게)

| 말 | 뜻 | 여기서는 |
| --- | --- | --- |
| **이미지** | 프로그램 + 필요한 라이브러리를 얼려 둔 "설치 CD". 읽기 전용 | `assist-world-db:jazzy` (ROS 2 Jazzy + CycloneDDS + assist_world·assist_arm 코드) |
| **컨테이너** | 이미지를 실제로 켠 "실행 중인 상자". 지우면 안의 변경은 사라짐 | `assist-world-db` |
| **바인드 마운트(-v)** | 노트북 폴더를 상자 안에 "창문"처럼 연결. 파일은 노트북에 있음 | `~/data/assist_arm` → 상자 안 `~/data/assist_arm` |
| **:ro** | 그 창문을 읽기 전용으로 | `table_layout.yaml` 폴더, CycloneDDS 설정 |
| **--network host** | 상자가 노트북과 같은 네트워크를 씀 → ROS 토픽이 그대로 보임 | DDS 가 `lo` 로 서로 찾음 |
| **ROS_DOMAIN_ID** | 같은 번호끼리만 토픽이 보임 | 로봇 스택과 같은 **80** (기본) |
| **--user** | 상자 안 프로그램을 노트북 사용자 권한으로 실행 | DB 파일이 root 소유로 안 생김 |

**왜 DB 를 따로 서버 컨테이너(PostgreSQL·MySQL)로 안 했나?**
- 지금 DB 는 SQLite = **파일 하나**. 서버가 필요 없고, 현상 님 `assist_arm.db` 도 SQLite 라 같은 방식으로 읽습니다.
- 서버 DB 로 바꾸면 현상 님 `datadb.py`·팀 코드까지 고쳐야 하고, 시연 노트북에 서버 하나가 더 떠야 합니다.
- 그래서 "DB 파일은 노트북 폴더, 그 파일을 다루는 노드는 컨테이너" 가 가장 단순하고 안전합니다.
  (여러 컴퓨터가 동시에 같은 DB 에 써야 하는 날이 오면 그때 PostgreSQL 컨테이너를 검토)

## 2. 구조

```
  노트북 (호스트)                                    컨테이너 assist-world-db
 ┌──────────────────────────────────────┐          ┌──────────────────────────────────┐
 │ ~/data/assist_arm/          (읽기·쓰기)│ ──-v──▶ │ ~/data/assist_arm/                │
 │   assist_arm.db   현상 님 DB ─────────┼──────────┼─▶ mode=ro 로 읽기만 (task_log,     │
 │   seats.yaml      task_manager 자리 ──┼──────────┼─▶  storage_inventory, seats)       │
 │   world_state.db  형님 DB ◀───────────┼──────────┼── world_bridge 가 여기에만 씀       │
 │                                       │          │                                  │
 │ assist_arm/config/          (읽기 전용)│ ─-v:ro─▶ │ /cfg/assist_arm/table_layout.yaml │
 │ ~/.config/cyclonedds/cyclonedds.xml   │ ─-v:ro─▶ │ /cfg/cyclonedds.xml               │
 │                                       │          │                                  │
 │ 로봇 스택 (도메인 80)                   │ ◀═DDS═▶  │  구독  /table/snapshot            │
 │   task_manager, 인식 노드 ...          │  (host   │        /assist/observing          │
 │                                       │  network)│  발행  /assist/world/objects      │
 │                                       │          │  서비스 /assist/world/reset_table  │
 └──────────────────────────────────────┘          └──────────────────────────────────┘
```

- 이미지 안에는 **코드만** 있습니다. DB·설정 파일은 전부 실행할 때 노트북에서 연결합니다.
- 컨테이너를 지워도(`stop.sh`) `world_state.db` 는 노트북에 남습니다.
- 현상 님 DB 는 SQLite `mode=ro` 로만 엽니다. 노트북에서 직접 돌릴 때와 똑같은 방식입니다.
  (SQLite 가 WAL 모드라서 읽는 쪽도 `-shm` 색인 파일은 만지므로 폴더 자체는 읽기·쓰기로 연결합니다. DB 내용은 안 바뀝니다.)

## 3. 명령

```bash
cd docker/assist_world      # 저장소 맨 위에서

./build.sh          # 이미지 만들기 (코드 바꾼 뒤에도 다시 실행). 1~2분
./test.sh           # 상자 안에서 단위 시험 (임시 DB 만 씀, 네트워크 끔)
./run.sh            # 실행 (백그라운드, 도메인 80)
docker logs -f assist-world-db                      # 로그 보기 (Ctrl+C 는 로그만 끔)
docker exec assist-world-db /entrypoint.sh show     # DB 를 표로 보기
./stop.sh           # 멈추고 지우기 (DB 파일은 남음)
```

노트북 쪽에서 확인 (평소 터미널, 도메인 80):

```bash
ros2 topic echo /assist/world/objects --field data
ros2 service call /assist/world/reset_table std_srvs/srv/Trigger   # 시연 전 식탁 기록만 지우기
```

바꿀 수 있는 값 (앞에 붙여 실행):

| 변수 | 기본값 | 뜻 |
| --- | --- | --- |
| `SRC_REPO` (build) | 이 저장소 (`../..`) | assist_world·assist_arm 코드를 가져올 저장소 |
| `ROS_DOMAIN_ID` (run) | `80` | 로봇 스택과 같은 번호 |
| `DATA_DIR` (run) | `~/data/assist_arm` | DB 폴더 |
| `LAYOUT_DIR` (run) | 이 저장소의 `src/cobot2/assist_arm/config` | `table_layout.yaml` 있는 폴더 |
| `NAME` (run/stop) | `assist-world-db` | 컨테이너 이름 |

예: 시험용 도메인으로 띄우기 `ROS_DOMAIN_ID=178 ./run.sh`

## 4. 지키는 것

- `yolo-detection` 등 다른 컨테이너는 건드리지 않습니다 (스크립트는 `assist-world-db` 이름만 지움).
- 노트북에 아무것도 설치하지 않습니다 (CycloneDDS 는 이미지 안에만).
- GPU 옵션 없음 (CPU 노트북).
- 도커 저장 위치는 `/data/docker` (이미지 약 1.3 GB, 대부분 기존 ROS 이미지와 공유).

## 5. 저장소 안 위치

- 이 폴더(`docker/assist_world`)에는 `COLCON_IGNORE` 가 있어서 `colcon build` 가 건너뜁니다.
- `build.sh` 가 코드를 복사해 두는 `src/` 는 `.gitignore` 로 커밋되지 않습니다.
