import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import reverse_geocoder as rg

# ==========================================
# 1. SETUP & UTILS
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def xyz_to_lat_lon(xyz):
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz_norm = xyz / np.maximum(norm, 1e-8)
    x, y, z = xyz_norm[..., 0], xyz_norm[..., 1], xyz_norm[..., 2]
    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon

# ==========================================
# 2. MODEL DEFINITIONS
# ==========================================
class CountryClassifierV2(nn.Module):
    def __init__(self, in_dim=768, num_classes=164):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(0.2),
            nn.Linear(in_dim, 768), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(384, num_classes)
        )
    def forward(self, x): return self.net(x)

class AdapterCombined(nn.Module):
    def __init__(self, in_dim=768, num_cells=75, hidden_dim=384):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(0.2),
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, 192), nn.GELU(), nn.Dropout(0.2)
        )
        self.cell_head = nn.Linear(192, num_cells)
        self.xyz_head = nn.Sequential(nn.Linear(192, 48), nn.GELU(), nn.Linear(48, 3))
        self.conf_head = nn.Sequential(nn.Linear(192, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        feat = self.trunk(x)
        cell_logits = self.cell_head(feat)
        xyz = F.normalize(self.xyz_head(feat), p=2, dim=-1)
        log_r = self.conf_head(feat)
        return cell_logits, xyz, log_r

# ==========================================
# 3. PUSH INFERENCE PIPELINE
# ==========================================
def generate_push_submission(
    test_features,
    adapter_75, adapter_100, country_model,
    centers_75, centers_100,
    cell2country_75, cell2country_100,
    w_prior=0.7,
    output_filename="submission_push_top5.csv"
):
    adapter_75.eval()
    adapter_100.eval()
    country_model.eval()

    with torch.no_grad():
        feat_t = torch.tensor(test_features, dtype=torch.float32).to(device)

        # Pass 1: Country Classifier
        c_logits = country_model(feat_t)
        c_probs = F.softmax(c_logits, dim=-1).cpu().numpy()

        # Pass 2: Adapter 75
        l75, xyz75, r75 = adapter_75(feat_t)
        p75 = F.softmax(l75, dim=-1).cpu().numpy()
        xyz75 = xyz75.cpu().numpy()
        r75 = r75.cpu().numpy().squeeze(-1)

        # Pass 3: Adapter 100
        l100, xyz100, r100 = adapter_100(feat_t)
        p100 = F.softmax(l100, dim=-1).cpu().numpy()
        xyz100 = xyz100.cpu().numpy()
        r100 = r100.cpu().numpy().squeeze(-1)

        N = feat_t.shape[0]
        final_lats, final_lons, final_radii = [], [], []

        for i in range(N):
            country_p = c_probs[i]
            max_country_conf = np.max(country_p) # Confidence metric

            # --- Model 1 (75 Cells) Vector ---
            priors_75 = np.array([country_p[cell2country_75[c]] for c in range(75)])
            rew_75 = p75[i] * (priors_75 ** w_prior)
            rew_75 /= (rew_75.sum() + 1e-8)
            top10_75 = np.argsort(rew_75)[-10:]
            vec_75 = np.sum(centers_75[top10_75] * (rew_75[top10_75, None] / rew_75[top10_75].sum()), axis=0)
            vec_75 = 0.75 * (vec_75 / np.linalg.norm(vec_75)) + 0.25 * xyz75[i]

            # --- Model 2 (100 Cells) Vector ---
            priors_100 = np.array([country_p[cell2country_100[c]] for c in range(100)])
            rew_100 = p100[i] * (priors_100 ** w_prior)
            rew_100 /= (rew_100.sum() + 1e-8)
            top10_100 = np.argsort(rew_100)[-10:]
            vec_100 = np.sum(centers_100[top10_100] * (rew_100[top10_100, None] / rew_100[top10_100].sum()), axis=0)
            vec_100 = 0.75 * (vec_100 / np.linalg.norm(vec_100)) + 0.25 * xyz100[i]

            # --- LEVER 2: BLEND 75-CELL AND 100-CELL SPHERE VECTORS ---
            blended_xyz = 0.60 * vec_75 + 0.40 * vec_100
            blended_xyz /= np.linalg.norm(blended_xyz)
            lat, lon = xyz_to_lat_lon(blended_xyz)

            # --- LEVER 1: ADAPTIVE RADIUS CALIBRATION ---
            base_r = np.expm1(0.6 * r75[i] + 0.4 * r100[i])
            
            # Dynamic scaling based on country confidence:
            if max_country_conf > 0.60:
                # High confidence -> aggressively shrink radius to score maximum bonus!
                r_scaled = base_r * 0.75 
            elif max_country_conf > 0.35:
                r_scaled = base_r * 0.90
            else:
                # Low confidence -> widen radius to stay safe from heavy penalty
                r_scaled = base_r * 1.25

            r_scaled = np.clip(r_scaled, 35.0, 5000.0)

            final_lats.append(lat)
            final_lons.append(lon)
            final_radii.append(r_scaled)

    df_out = pd.DataFrame({
        'image_id': test_ids,
        'pred_lat': final_lats,
        'pred_lon': final_lons,
        'pred_radius_km': final_radii
    })
    df_out.to_csv(output_filename, index=False)
    print(f"Generated Push Submission -> {output_filename}")