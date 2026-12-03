cmake_minimum_required(VERSION 3.8)
project(assist_arm_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/UserLandmarks.msg"
  "msg/Gesture.msg"
  "msg/SpillResult.msg"
  "msg/SafetyStatus.msg"
  "msg/TaskRequest.msg"
  "msg/HandTable.msg"
  "msg/AssistRequest.msg"
  "msg/HandLandmarks.msg"
  "msg/WatchState.msg"
  "msg/SafetyState.msg"
  "msg/RobotState.msg"
  "msg/DetectedObject.msg"
  "msg/Suggestion.msg"
  "msg/SuggestionFeedback.msg"
  "msg/CupLevel.msg"
  "srv/GetSnapshot.srv"
  "srv/RegisterGesture.srv"
  "srv/SetSafetyMode.srv"
  "srv/ScanSpillRegion.srv"
  DEPENDENCIES std_msgs geometry_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
