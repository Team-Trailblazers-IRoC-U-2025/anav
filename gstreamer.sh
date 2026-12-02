#!/bin/bash

gst-launch-1.0 \
v4l2src device=/dev/video4 ! \
video/x-raw, width=640, height=480, framerate=30/1 ! \
videoconvert ! x264enc tune=zerolatency bitrate=500 speed-preset=superfast ! \
rtph264pay config-interval=1 pt=96 ! \
udpsink host=10.189.55.22 port=5600
