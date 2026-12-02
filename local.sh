#!/bin/bash

./gstreamer.sh > >(sed 's/^/[GStreamer] /') 2>&1 &
./uxrce.sh     > >(sed 's/^/[uXRCE-DDS] /') 2>&1 &

wait
