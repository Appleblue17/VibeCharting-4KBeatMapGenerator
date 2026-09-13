# BRAINSTORM

> 初期企划文档，用于记录项目的灵感、想法、设计思路、功能规划等，不属于正式技术文档。


OK, now I have the full picture of Mapperatorinator. Maybe it's time to start to discuss and brainstorm some ideas for our project. I will try to write down some ideas and thoughts here, and we can discuss them later.

Overall, I think the methodology and model of Mapperatorinator may be somewhat too "straight forward" and not elegant enough. I will try to list some limitations that I guess it may have:

1. It directly cut the raw audio into small segments of 8ms, and the produced notes are also in 10ms resolution, ignoring the rhythmic and musical structure of the song. Although post-processing like `SNAPPING` label and re-snapping is applied, I am worried that the quality of onset / beat detection and alignment may not be good enough, **which is crucial for the game playability and user experience**.

2. Due to the "quantization" strategy of Mapperatorinator, the model is inevitably large and complex since every 8ms/10ms segment is treated as a separate input, and thus limit the context window of the model and add up training difficulty. Besides, most of the segments may be silent, unimportant or "noisy" (e.g., a heavy bass drop produces waves across two segments).

How do you think?

---

Yes, I get your point, and you suggestions (directions) are very valuable. But let me continue first to explain my ideas and thoughts:

Actually you have already pointed out (direction B). My main idea is: instead of directly cutting the audio into small segments, we can first detect the onset / beat / rhythm structure of the song (BPM, time signature, etc.), and then sample the audio based on the detected structure. Plus, we can also ask the decoder to put note on the detected onset / beat positions (e.g., every 1/16 beat). This way, we can reduce the number of segments and increase the context window of the model, and the processing is more "musical" and elegant.

Something I worry: Some songs may have complex rhythm structure (sudden triplet, 3/4, etc.), or even tempo change, so maybe one song will be divided into several segments with different rhythm structure.

About your questions:
1. Both: beat Mapperatorinator on playability and quality, and build a usable tool. But novelty is not the main goal, we use whatever methods that work best for our purpose.
2. No need to worry about the dataset, there are thousands of songs and charts available on osu
3. Train on server, but the resource is limited, so we need to be careful about the model size and overall complexity.



Okay, you bring out many good points. Firstly, yes, `.osu` files already provide the timing and beat information, and my intention is to include them in the input. Even during inference, these information (including sections) are also required to be provided. In this way, we do not need to detect the song structure and there is no risk of mis-detection.

There are some points I haven't heard of, mind explaining more about them?
1. multi-rate sampling: "Use a convolutional/hierarchical stem that (a) captures onsets at high local resolution, then (b) downsamples progressively (wav2vec/Conformer/U-Net style) so the transformer runs at a low rate but retains local detail. That decouples "context length" from "onset resolution" — which is the thing you actually want. This is strictly better than either extreme (dense-everywhere = expensive; beat-pooled = lossy)."
2. "(b) a hierarchical (bar, beat, subdivision-denominator, position) tokenization. Option (b) is more compact and more "musical," and is exactly the REMI-family idea."
3. Non-autoregressive decoding: "conditional multi-label temporal segmentation"



I think most of your points are very good and valuable. Let me try to summarize a bit, please check if I understand correctly:

1. Audio preprocessing: Use mel-spectrogram as input, and use a convolutional/hierarchical (similar to CNN) layers to extract features and downsample the input, so that the transformer can run at a lower rate but still retain local detail. This is good because we can sample at very high resolution (e.g., 16kHz in wav2vec), while still keeping the context length long and model efficient.
2. Encoding: conventional transformer encoder, with added metadata (BPM, artist, etc., we may discuss later) and "positional encoding" (bar index, beat-in-bar, subdivision) to help the model understand the musical structure.
3. Decoding: Use only two prediction types to represent the whole chart: onset and sustain, which is very compact and elegant. 

But, I don't quite understand your point about "non-autoregressive decoding". How is it different from the transformer decoder? And, is the model predict the four tracks simultaneously at one time, or predict one track at a time, or predict multiple rows at one time?



You mean that NAR will predict all the notes in the song/section (T rows) in a single pass?