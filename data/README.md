# Dataset inputs

The datasets are not redistributed and must be downloaded from their original sources.

Paths are relative to the checkout root. The SHA-256 values were computed from the local raw files.

| Dataset | Records | Views | Classes | Source | Expected local file | SHA-256 |
|---|---:|---:|---:|---|---|---|
| Handwritten | 2000 | 6 | 10 | [Pinned Multi-view-datasets collection](https://github.com/ChuanbinZhang/Multi-view-datasets/tree/03ead31e6538322e4e0701c3c28a01595c1a015d) | `data/raw/Handwritten.mat` | `6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44` |
| Caltech101-7 | 1474 | 6 | 7 | [Pinned Multi-view-datasets collection](https://github.com/ChuanbinZhang/Multi-view-datasets/tree/03ead31e6538322e4e0701c3c28a01595c1a015d) | `data/raw/Caltech101-7.mat` | `47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e` |
| OutdoorScene | 2688 | 4 | 8 | [Pinned Multi-view-datasets collection](https://github.com/ChuanbinZhang/Multi-view-datasets/tree/03ead31e6538322e4e0701c3c28a01595c1a015d) | `data/raw/OutdoorScene.mat` | `dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498` |
| NUS-WIDE | 2400 | 5 | 12 | [Pinned Multi-view-datasets collection](https://github.com/ChuanbinZhang/Multi-view-datasets/tree/03ead31e6538322e4e0701c3c28a01595c1a015d) | `data/raw/NUS-WIDE.mat` | `f1171f38374ea3645975de25ebc4b71f077a4365270906d6aadfc76118b7cf84` |
| MNIST-10k | 10000 | 3 | 10 | [Pinned Multi-view-datasets collection](https://github.com/ChuanbinZhang/Multi-view-datasets/tree/03ead31e6538322e4e0701c3c28a01595c1a015d) | `data/raw/MNIST-10k.mat` | `57b9fc39779df618a62ad0d0000c765630a9a655d97bc54ac91624e3108fa177` |
| ALOI | 10800 | 4 | 100 | [Pinned Multi-view-datasets collection](https://github.com/ChuanbinZhang/Multi-view-datasets/tree/03ead31e6538322e4e0701c3c28a01595c1a015d) | `data/raw/ALOI.mat` | `881eadc282966c16bb3b6b4cd795f851301fe78d5a8cda16d72e0808703ea105` |
| Reuters | 18758 | 5 | 6 | [yeqinglee/mvdata](https://github.com/yeqinglee/mvdata) | `data/raw/yeqinglee/Reuters.mat` | `2d162578af29b0506bcc23999cb37e2dfd04fe7fd2815ab4ceaa99f696c63aff` |
| NUS-WIDE-OBJ | 30000 | 5 | 31 | [yeqinglee/mvdata](https://github.com/yeqinglee/mvdata) | `data/raw/yeqinglee/NUSWIDEOBJ.mat` | `b26af5c76f42df42bc45a8b7f7f4387f73f7ce4a8349ead80427b05a3ee9ac88` |
| YouTubeFace | 101499 | 5 | 31 | [S?MVTC dataset listing](https://drive.google.com/embeddedfolderview?id=1bq2NLOnfbQngOLiUu-3a4idFJTOaHUjM) | `data/raw/large/YouTubeFace_sel_fea.mat` | `3ff8ff6df7b849dde1e1e8ad20ae4e119b7fd9199295cfdbbc54f42137b944e2` |

The supplied Reuters and NUS-WIDE-OBJ copies are pinned in [CHECKSUMS.txt](raw/yeqinglee/CHECKSUMS.txt). The YouTubeFace source filename is `YoutubeFace_sel.mat`. Place the file under the local filename shown above.
