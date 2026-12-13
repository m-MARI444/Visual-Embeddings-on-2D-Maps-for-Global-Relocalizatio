# Using a saved map and camera pairs

## Map and coordinate conventions

Use an axis-aligned, trinary ROS occupancy map with 0.05 m cells, at most 2,048 cells along either side. The origin is the lower-left corner. Images store the top row first. Use metres and radians throughout, with x forward, y left and positive yaw counterclockwise. Use the same optimized map frame for the visual nodes and the grid.

```yaml
image: floor.pgm
resolution: 0.05
origin: [0.0, 0.0, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
```

## Create the visual index

Register camera exposures to the mapping trajectory before indexing. Use timestamps and odometry to compensate for the motion between exposures. Each exposure has a zero-based node row. Node identifiers from a graph database must be converted to row indices. The two cameras in a pair can refer to different nodes.

| File | Shape | Meaning |
|---|---|---|
| `pairs.npy` | N × 2 × 200 × 320 × 3 | RGB pixels in front, rear order, uint8 |
| `nodes.npy` | M × 2 | Planar node coordinates in metres |
| `groups.npy` | N × 2 | Integer node rows, front and rear |

The optional encoder uses [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) with local weights. Use a trusted local checkout since the encoder loads its Python entry point. The optional person mask expects the November 2022 [NanoDet model](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet). The wrapper checks the detector checksum before loading it. Both models are external dependencies.

```bash
python -m pip install '.[images]'
python examples/build_index.py mapping index.npz \
  --checkout /path/to/dinov2 --weights /path/to/dinov2_vits14_pretrain.pth \
  --detector /path/to/object_detection_nanodet_2022nov.onnx
```

The detector is optional. Use the same detector, camera ordering and preprocessing for references and queries. The encoder resizes RGB to 224 × 140 pixels and outputs one normalized 384-dimensional descriptor per image. The signature checks the encoder weights and input size. It cannot detect swapped cameras, a different detector or changed calibration.

To build a thumbnail index without model weights, run the following command.

```bash
python examples/build_index.py mapping thumbnails.npz --thumbnail
```

For the masked comparison, add the same `--detector` argument to both builds. In the query example below, import `ThumbnailEncoder` from `visual_map.imaging` and use `encoder = ThumbnailEncoder()`. If you skipped the detector, omit detector setup and call `vectors = encoder(images)` on the unmasked pair. Rebuild both the index and queries when changing encoders.

For precomputed descriptors, create the index directly.

```python
import numpy as np
from visual_map import VisualIndex

index = VisualIndex(
    np.load("vectors.npy"),  # N x 2 x D, unit norm along D
    np.load("nodes.npy"),
    np.load("groups.npy"),
    signature="my-encoder-v1",
)
index.save("index.npz")
```

## Prepare one query

Synchronize the scan and camera exposures. Mark invalid ranges as NaN. Laser angles are measured in the laser frame. The offset gives the laser position and heading in the robot base frame. The matcher keeps every second beam, filters to 0.15–25 m and requires 30–10,000 valid sampled beams.

```python
import numpy as np
from visual_map.imaging import Encoder, People, masked_rgb

encoder = Encoder("/path/to/dinov2", "/path/to/dinov2_vits14_pretrain.pth")
detector = People("/path/to/object_detection_nanodet_2022nov.onnx")
images = np.load("query_rgb.npy")  # 2 x 200 x 320 x 3
vectors = encoder([masked_rgb(img, detector(img)) for img in images])
np.savez(
    "query.npz",
    vectors=vectors,
    signature=encoder.signature,
    ranges=np.load("ranges.npy"),
    angles=np.load("angles.npy"),
    laser_offset=np.load("laser_offset.npy"),  # [dx, dy, dyaw]
)
```

When using precomputed vectors, supply the corresponding signature instead. Use the CLI from the repository root. Policies are `front`, `rear`, `front_first` and `rear_first`.

## Interpreting a pose

The scan matcher returns the base pose at the scan instant. For a sequence, pass verified hypotheses to `RotationConsensusEngine.add_step_hypotheses` with odometry relative to the start. Express translation in the starting base frame. The engine aligns hypotheses to the initial instant before clustering. The default requires three distinct headings at least 25 degrees apart. Reset it between starts. The reported confidence is a heuristic.
