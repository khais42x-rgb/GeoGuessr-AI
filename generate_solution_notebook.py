import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI Club Geolocation Hackathon — Final Solution\n",
            "**Team:** ke bros  \n",
            "**Best Score:** 52.38851 (Test Set 1) / 52.35932 (Test Set 2)  \n",
            "**Model:** OpenAI CLIP ViT-L/14 (QuickGELU) + Multi-Task Geo-Adapter + Country Prior (w=0.70)  \n",
            "**Compliance:** 100% offline. Generic open_clip only. No GeoCLIP/StreetCLIP."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import random\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import torch\n",
            "import torch.nn as nn\n",
            "import torch.nn.functional as F\n",
            "from torch.utils.data import Dataset, DataLoader\n",
            "from PIL import Image\n",
            "import open_clip\n",
            "import reverse_geocoder as rg\n",
            "\n",
            "def seed_everything(seed=42):\n",
            "    random.seed(seed)\n",
            "    os.environ['PYTHONHASHSEED'] = str(seed)\n",
            "    np.random.seed(seed)\n",
            "    torch.manual_seed(seed)\n",
            "    if torch.cuda.is_available():\n",
            "        torch.cuda.manual_seed(seed)\n",
            "    torch.backends.cudnn.deterministic = True\n",
            "\n",
            "seed_everything(42)\n",
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
            "print(f'Device: {device}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Rules Compliance\n",
            "Frozen generic OpenAI CLIP ViT-L/14 (QuickGELU) via open_clip. All task heads trained from scratch."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Loading pure OpenAI CLIP ViT-L/14 (QuickGELU)...')\n",
            "clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(\n",
            "    'ViT-L-14-quickgelu', pretrained='openai'\n",
            ")\n",
            "clip_model = clip_model.to(device).eval()\n",
            "print('CLIP loaded successfully. Compliant.')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Coordinate Utilities"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def latlon_to_xyz(la, lo):\n",
            "    lar, lor = np.radians(la), np.radians(lo)\n",
            "    return np.stack([np.cos(lar)*np.cos(lor), np.cos(lar)*np.sin(lor), np.sin(lar)], axis=-1)\n",
            "\n",
            "def xyz_to_latlon(xyz):\n",
            "    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8, None)\n",
            "    return (\n",
            "        np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))),\n",
            "        np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))\n",
            "    )"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Model Architectures\n",
            "- CountryClassifierV2 (164 classes, 80% val acc)\n",
            "- AdapterV2 (75 geocells + XYZ + radius)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "class CountryClassifierV2(nn.Module):\n",
            "    def __init__(self, in_dim=768, num_classes=164):\n",
            "        super().__init__()\n",
            "        self.net = nn.Sequential(\n",
            "            nn.LayerNorm(in_dim), nn.Dropout(0.2),\n",
            "            nn.Linear(in_dim, 768), nn.GELU(), nn.Dropout(0.3),\n",
            "            nn.Linear(768, 384), nn.GELU(), nn.Dropout(0.2),\n",
            "            nn.Linear(384, num_classes)\n",
            "        )\n",
            "    def forward(self, x):\n",
            "        return self.net(x)\n",
            "\n",
            "class AdapterV2(nn.Module):\n",
            "    def __init__(self, feat_dim=768, n_cells=75, dropout=0.4):\n",
            "        super().__init__()\n",
            "        self.trunk = nn.Sequential(\n",
            "            nn.LayerNorm(feat_dim), nn.Dropout(dropout),\n",
            "            nn.Linear(feat_dim, 384), nn.GELU(), nn.Dropout(dropout),\n",
            "            nn.Linear(384, 192), nn.GELU(), nn.Dropout(dropout * 0.5),\n",
            "        )\n",
            "        self.cell_head = nn.Linear(192, n_cells)\n",
            "        self.xyz_head = nn.Sequential(nn.Linear(192, 48), nn.GELU(), nn.Linear(48, 3))\n",
            "        self.conf_head = nn.Sequential(nn.Linear(192, 32), nn.GELU(), nn.Linear(32, 1))\n",
            "\n",
            "    def forward(self, feats):\n",
            "        h = self.trunk(feats)\n",
            "        cell_logits = self.cell_head(h)\n",
            "        xyz = F.normalize(self.xyz_head(h), dim=-1, eps=1e-8)\n",
            "        log_r = self.conf_head(h).squeeze(-1)\n",
            "        return cell_logits, xyz, log_r\n",
            "\n",
            "print('Architectures defined.')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Load Weights + Inference (w=0.70 Country Prior)\n",
            "This cell generates the winning submission CSV."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "TEST_DIR = 'test_images_sampled' if os.path.exists('test_images_sampled') else (\n",
            "    'final_test_set/photo_pull' if os.path.exists('final_test_set/photo_pull') else 'test_images'\n",
            ")\n",
            "ADAPTER_PATH = 'models/adapter_combined.pth'\n",
            "COUNTRY_PATH = 'models/country_classifier_v2.pth'\n",
            "WEIGHT = 0.70\n",
            "ALPHA = 0.75\n",
            "TOP_K = 10\n",
            "\n",
            "print(f'Test images from: {TEST_DIR}')\n",
            "\n",
            "# Load country classifier\n",
            "cc = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)\n",
            "country_list = cc['country_list']\n",
            "country_to_idx = {c: i for i, c in enumerate(country_list)}\n",
            "country_model = CountryClassifierV2(768, cc['n_classes'])\n",
            "country_model.load_state_dict(cc['model_state_dict'])\n",
            "country_model.to(device).eval()\n",
            "\n",
            "# Load adapter\n",
            "ac = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)\n",
            "n_cells = ac['n_cells']\n",
            "cell_latlon = ac['cell_latlon']\n",
            "adapter = AdapterV2(768, n_cells, ac.get('dropout', 0.4))\n",
            "adapter.load_state_dict(ac['model_state_dict'])\n",
            "adapter.to(device).eval()\n",
            "\n",
            "cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]\n",
            "cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]\n",
            "cell_to_country_idx = [country_to_idx.get(c, country_to_idx.get('OTHER', -1)) for c in cell_countries]\n",
            "cell_xyz_np = latlon_to_xyz(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)\n",
            "\n",
            "filenames = sorted([\n",
            "    f for f in os.listdir(TEST_DIR)\n",
            "    if f.lower().endswith(('.jpg', '.jpeg', '.png')) and not f.startswith('._')\n",
            "])\n",
            "print(f'Found {len(filenames)} images')\n",
            "\n",
            "class SimpleDataset(Dataset):\n",
            "    def __init__(self, fnames, img_dir, proc):\n",
            "        self.fnames = fnames\n",
            "        self.img_dir = img_dir\n",
            "        self.proc = proc\n",
            "    def __len__(self):\n",
            "        return len(self.fnames)\n",
            "    def __getitem__(self, idx):\n",
            "        try:\n",
            "            img = Image.open(os.path.join(self.img_dir, self.fnames[idx])).convert('RGB')\n",
            "            return self.proc(img), idx, True\n",
            "        except:\n",
            "            return torch.zeros(3, 224, 224), idx, False\n",
            "\n",
            "loader = DataLoader(SimpleDataset(filenames, TEST_DIR, clip_preprocess), batch_size=32, shuffle=False)\n",
            "test_feats = torch.zeros((len(filenames), 768), dtype=torch.float32)\n",
            "\n",
            "with torch.no_grad():\n",
            "    for pvs, idxs, valids in loader:\n",
            "        pvs = pvs.to(device)\n",
            "        f = clip_model.encode_image(pvs)\n",
            "        f = f / f.norm(dim=-1, keepdim=True)\n",
            "        for i in range(len(idxs)):\n",
            "            if valids[i]:\n",
            "                test_feats[idxs[i].item()] = f[i].cpu()\n",
            "\n",
            "test_feats_t = test_feats.to(device)\n",
            "\n",
            "with torch.no_grad():\n",
            "    c_logits, pred_xyz, pred_log_r = adapter(test_feats_t)\n",
            "    cnt_logits = country_model(test_feats_t)\n",
            "    cell_probs = F.softmax(c_logits, dim=-1).cpu().numpy()\n",
            "    cnt_probs = F.softmax(cnt_logits, dim=-1).cpu().numpy()\n",
            "    pred_xyz = pred_xyz.cpu().numpy()\n",
            "    radii = np.clip(np.expm1(pred_log_r.cpu().numpy()), 50.0, 5000.0)\n",
            "\n",
            "final_lats, final_lons = [], []\n",
            "for i in range(len(filenames)):\n",
            "    c_p = cell_probs[i].copy()\n",
            "    cnt_p = cnt_probs[i]\n",
            "    priors = np.array([\n",
            "        cnt_p[cell_to_country_idx[c]] if cell_to_country_idx[c] >= 0 else 0.0\n",
            "        for c in range(n_cells)\n",
            "    ])\n",
            "    rew = c_p * (priors ** WEIGHT)\n",
            "    rew = rew / (rew.sum() + 1e-12)\n",
            "    top_idx = np.argsort(rew)[-TOP_K:]\n",
            "    top_p = rew[top_idx]\n",
            "    top_p = top_p / top_p.sum()\n",
            "    cell_vec = (cell_xyz_np[top_idx] * top_p[:, None]).sum(axis=0)\n",
            "    cell_vec = cell_vec / np.linalg.norm(cell_vec)\n",
            "    final_xyz = ALPHA * cell_vec + (1 - ALPHA) * pred_xyz[i]\n",
            "    final_xyz = final_xyz / np.linalg.norm(final_xyz)\n",
            "    la, lo = xyz_to_latlon(final_xyz)\n",
            "    final_lats.append(la)\n",
            "    final_lons.append(lo)\n",
            "\n",
            "df = pd.DataFrame({\n",
            "    'image_id': filenames,\n",
            "    'pred_lat': final_lats,\n",
            "    'pred_lon': final_lons,\n",
            "    'pred_radius_km': radii\n",
            "})\n",
            "out_csv = 'submission_country_prior_v2_w0.7.csv'\n",
            "df.to_csv(out_csv, index=False)\n",
            "print(f'Generated {out_csv} with {len(df)} rows')\n",
            "print(df.head())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Ablations (What We Tried and Discarded)\n",
            "- DINOv2 backbone: much worse than CLIP (3549 km vs 1108 km median)\n",
            "- Horizontal flip / multi-scale TTA: broke driving-side cues (score 50.45)\n",
            "- Nearest-neighbor retrieval/snapping: test images were novel (score 50.53-50.70)\n",
            "- Logit-space Bayes fusion: broke probabilities (score -1.19)\n",
            "- CSV blending / high w (>=1.0): lost country bonus or collapsed to centroids\n",
            "- OCR watermarks: too blurry/compressed to read\n",
            "\n",
            "Best model remained Country Prior v2 with w=0.70."
        ]
    }
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"}
    },
    "cells": cells
}

with open("solution.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Created solution.ipynb successfully!")
print("Next: open it and click Kernel -> Restart & Run All")