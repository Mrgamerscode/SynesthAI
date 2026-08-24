#!/bin/bash

RESPONSE=$(curl -s -X POST http://localhost:8000/jobs/create \
  -F "audio=@/d/Hue Man Entertainment/synesthai/data/input/audio/ytmp3free.cc_i-was-a-prisoner-in-your-skull-youtubemp3free.org.mp3" \
  -F "videos=@/d/Hue Man Entertainment/synesthai/data/input/videos/exordium-a-rotoscoped-fantasy-epic-by-gorgonaut-ytmp4.savetube.vip.mp4" \
  -F "chaos_factor=0.4" \
  -F "cut_density=medium" \
  -F "effect_intensity=0.8" \
  -F "style_preset=horror")

echo "Response: $RESPONSE"

# Extract job_id
JOB_ID=$(echo $RESPONSE | grep -o '"job_id":"[^"]*"' | cut -d'"' -f4)
echo ""
echo "Job ID: $JOB_ID"
echo ""
echo "Poll status with:"
echo "  curl http://localhost:8000/jobs/$JOB_ID/status"
echo ""
echo "Download when complete with:"
echo "  curl -OJ http://localhost:8000/jobs/$JOB_ID/download"
