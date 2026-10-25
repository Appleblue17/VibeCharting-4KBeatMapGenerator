#!/bin/bash
A=/hpc2hdd/home/dsaa2012_056/vc4k/repo/data/vc4k/samples/1359424_3618014/audio.mp3
module load anaconda3 2>/dev/null
echo "host=$(hostname) LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
for b in /hpc2ssd/softwares/ffmpeg/bin/ffprobe /hpc2ssd/softwares/ffmpeg/ffprobe; do
  echo "=== $b (after module load) ==="
  "$b" -of json -show_format -show_streams "$A" >/tmp/o_$$ 2>/tmp/e_$$; rc=$?
  echo "rc=$rc bytes=$(wc -c </tmp/o_$$)"
  head -c 100 /tmp/o_$$; echo
  echo "stderr head:"; head -2 /tmp/e_$$; rm -f /tmp/o_$$ /tmp/e_$$
done
