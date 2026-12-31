from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swish(x)

def normalize(in_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

class Downsample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
        return self.conv(x)

class Upsample(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)

class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.norm1 = normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, self.out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = normalize(self.out_channels)
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            self.conv_out = nn.Conv2d(in_channels, self.out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        x = self.conv1(swish(self.norm1(x_in)))
        x = self.conv2(swish(self.norm2(x)))
        if self.in_channels != self.out_channels:
            x_in = self.conv_out(x_in)
        return x + x_in

class AttnBlock(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.norm = normalize(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1)
        k = k.reshape(b, c, h * w)
        w_ = torch.bmm(q, k) * (c ** -0.5)
        w_ = F.softmax(w_, dim=2)
        v = v.reshape(b, c, h * w)
        h_ = torch.bmm(v, w_.permute(0, 2, 1)).reshape(b, c, h, w)
        return x + self.proj_out(h_)

class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        nf: int = 64,
        emb_channels: int = 256,
        ch_mult: tuple[int, ...] = (1, 2, 2, 4, 4, 8),
        num_res_blocks: int = 2,
        resolution: int = 512,
        attn_resolutions: tuple[int, ...] = (16,),
    ) -> None:
        super().__init__()
        self.num_resolutions = len(ch_mult)
        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        blocks: list[nn.Module] = [nn.Conv2d(in_channels, nf, kernel_size=3, stride=1, padding=1)]

        for i in range(self.num_resolutions):
            block_in_ch = nf * in_ch_mult[i]
            block_out_ch = nf * ch_mult[i]
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(block_in_ch, block_out_ch))
                block_in_ch = block_out_ch
                if curr_res in attn_resolutions:
                    blocks.append(AttnBlock(block_in_ch))
            if i != self.num_resolutions - 1:
                blocks.append(Downsample(block_in_ch))
                curr_res = curr_res // 2

        blocks.append(ResBlock(block_in_ch, block_in_ch))
        blocks.append(AttnBlock(block_in_ch))
        blocks.append(ResBlock(block_in_ch, block_in_ch))
        blocks.append(normalize(block_in_ch))
        blocks.append(nn.Conv2d(block_in_ch, emb_channels, kernel_size=3, stride=1, padding=1))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x

class Generator(nn.Module):
    def __init__(
        self,
        nf: int = 64,
        emb_dim: int = 256,
        ch_mult: tuple[int, ...] = (1, 2, 2, 4, 4, 8),
        res_blocks: int = 2,
        img_size: int = 512,
        attn_resolutions: tuple[int, ...] = (16,),
    ) -> None:
        super().__init__()
        self.ch_mult = ch_mult
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = res_blocks
        block_in_ch = nf * ch_mult[-1]
        curr_res = img_size // (2 ** (self.num_resolutions - 1))

        blocks: list[nn.Module] = [
            nn.Conv2d(emb_dim, block_in_ch, kernel_size=3, stride=1, padding=1),
            ResBlock(block_in_ch, block_in_ch),
            AttnBlock(block_in_ch),
            ResBlock(block_in_ch, block_in_ch),
        ]

        for i in reversed(range(self.num_resolutions)):
            block_out_ch = nf * ch_mult[i]
            for _ in range(res_blocks):
                blocks.append(ResBlock(block_in_ch, block_out_ch))
                block_in_ch = block_out_ch
                if curr_res in attn_resolutions:
                    blocks.append(AttnBlock(block_in_ch))
            if i != 0:
                blocks.append(Upsample(block_in_ch))
                curr_res = curr_res * 2

        blocks.append(normalize(block_in_ch))
        blocks.append(nn.Conv2d(block_in_ch, 3, kernel_size=3, stride=1, padding=1))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x

class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int = 1024, emb_dim: int = 256, beta: float = 0.25) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.emb_dim = emb_dim
        self.beta = beta
        self.embedding = nn.Embedding(codebook_size, emb_dim)

    def get_codebook_feat(self, indices: torch.Tensor, shape: tuple[int, int, int, int]) -> torch.Tensor:
        z_q = F.embedding(indices.reshape(-1), self.embedding.weight).view(shape)
        return z_q.permute(0, 3, 1, 2).contiguous()

class TransformerSALayer(nn.Module):
    def __init__(self, embed_dim: int = 512, nhead: int = 8, dim_mlp: int = 1024, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, nhead, dropout=dropout)
        self.linear1 = nn.Linear(embed_dim, dim_mlp)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_mlp, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, tgt: torch.Tensor, query_pos: torch.Tensor | None = None) -> torch.Tensor:
        tgt2 = self.norm1(tgt)
        q = k = tgt2 if query_pos is None else tgt2 + query_pos
        tgt2 = self.self_attn(q, k, value=tgt2)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        return tgt + self.dropout2(tgt2)

class FuseSFTBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.encode_enc = ResBlock(2 * in_ch, out_ch)
        self.scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )
        self.shift = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, enc_feat: torch.Tensor, dec_feat: torch.Tensor, w: float = 1.0) -> torch.Tensor:
        enc_feat = self.encode_enc(torch.cat([enc_feat, dec_feat], dim=1))
        scale = self.scale(enc_feat)
        shift = self.shift(enc_feat)
        residual = w * (dec_feat * scale + shift)
        return dec_feat + residual

class CodeFormer(nn.Module):

    def __init__(
        self,
        dim_embd: int = 512,
        n_head: int = 8,
        n_layers: int = 9,
        codebook_size: int = 1024,
        connect_list: tuple[str, ...] = ("32", "64", "128", "256"),
    ) -> None:
        super().__init__()
        self.connect_list = connect_list
        self.encoder = Encoder(
            in_channels=3,
            nf=64,
            emb_channels=256,
            ch_mult=(1, 2, 2, 4, 4, 8),
            num_res_blocks=2,
            resolution=512,
            attn_resolutions=(16,),
        )
        self.quantize = VectorQuantizer(codebook_size=codebook_size, emb_dim=256, beta=0.25)
        self.generator = Generator(
            nf=64,
            emb_dim=256,
            ch_mult=(1, 2, 2, 4, 4, 8),
            res_blocks=2,
            img_size=512,
            attn_resolutions=(16,),
        )

        self.position_emb = nn.Parameter(torch.zeros(256, dim_embd))
        self.feat_emb = nn.Linear(256, dim_embd)
        self.ft_layers = nn.Sequential(
            *[TransformerSALayer(embed_dim=dim_embd, nhead=n_head, dim_mlp=dim_embd * 2, dropout=0.0) for _ in range(n_layers)]
        )
        self.idx_pred_layer = nn.Sequential(
            nn.LayerNorm(dim_embd),
            nn.Linear(dim_embd, codebook_size, bias=False),
        )

        channels = {"16": 512, "32": 256, "64": 256, "128": 128, "256": 128, "512": 64}
        self.fuse_convs_dict = nn.ModuleDict({f_size: FuseSFTBlock(channels[f_size], channels[f_size]) for f_size in connect_list})

    def forward(self, x: torch.Tensor, w: float = 0.65, adain: bool = True) -> torch.Tensor:
        enc_feat_dict: dict[str, torch.Tensor] = {}
        out_list = [int(k) for k in self.connect_list]
        x_enc = x
        for i, block in enumerate(self.encoder.blocks):
            x_enc = block(x_enc)
            if i in (2, 5, 8, 11, 14):
                res_int = int(x_enc.shape[-1])
                if res_int in out_list:
                    enc_feat_dict[str(res_int)] = x_enc.clone()

        lq_feat = x_enc
        pos_emb = self.position_emb.unsqueeze(1).repeat(1, x.shape[0], 1)
        query_emb = self.feat_emb(lq_feat.flatten(2).permute(2, 0, 1))
        for layer in self.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb)

        logits = self.idx_pred_layer(query_emb).permute(1, 0, 2)
        soft_one_hot = F.softmax(logits, dim=2)
        _, top_idx = torch.topk(soft_one_hot, 1, dim=2)
        quant_feat = self.quantize.get_codebook_feat(top_idx, shape=(x.shape[0], 16, 16, 256))

        if adain:
            quant_feat = _adaptive_instance_normalization(quant_feat, lq_feat)

        x_dec = quant_feat
        for i, block in enumerate(self.generator.blocks):
            x_dec = block(x_dec)
            if i in (10, 13, 16, 19) and w > 0.0:
                res_key = str(int(x_dec.shape[-1]))
                if res_key in enc_feat_dict:
                    x_dec = self.fuse_convs_dict[res_key](enc_feat_dict[res_key], x_dec, w=w)

        return x_dec

def _adaptive_instance_normalization(content_feat: torch.Tensor, style_feat: torch.Tensor) -> torch.Tensor:
    size = content_feat.size()
    style_mean = style_feat.view(size[0], size[1], -1).mean(dim=2).view(size[0], size[1], 1, 1)
    style_std = (style_feat.view(size[0], size[1], -1).var(dim=2, unbiased=False) + 1e-5).sqrt().view(size[0], size[1], 1, 1)
    content_mean = content_feat.view(size[0], size[1], -1).mean(dim=2).view(size[0], size[1], 1, 1)
    content_std = (content_feat.view(size[0], size[1], -1).var(dim=2, unbiased=False) + 1e-5).sqrt().view(size[0], size[1], 1, 1)
    return ((content_feat - content_mean) / content_std) * style_std + style_mean

def load_codeformer(weights_path: Path, device: str = "cpu") -> CodeFormer:
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    state = ckpt.get("params_ema") or ckpt.get("params") or ckpt if isinstance(ckpt, dict) else ckpt
    model = CodeFormer()
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model

@torch.no_grad()
def restore_face_rgb(
    model: CodeFormer,
    face_rgb_512: np.ndarray,
    fidelity: float = 0.65,
    device: str = "cpu",
) -> np.ndarray:
    arr = (face_rgb_512.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    use_amp = device == "cuda"
    with torch.amp.autocast(device_type=tensor.device.type, enabled=use_amp):
        out = model(tensor, w=float(np.clip(fidelity, 0.0, 1.0)), adain=True)
    out_np = ((out.float().squeeze(0).permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return out_np
