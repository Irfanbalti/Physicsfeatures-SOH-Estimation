"""PP snippet encoder and physics-regularized training hooks."""

# =============================================================================
# PP COMPATIBILITY BLOCK
# Run once after the original notebook and before run_pp_controlled().
# =============================================================================
class SnippetPhysicsGuidedTransformer(nn.Module):
    def __init__(
        self,
        n_ch=7,
        n_shared=5,
        n_pack=8,
        d=64,
        heads=4,
        layers=2,
        wt=32,
        T=128,
    ):
        super().__init__()

        self.t_in = nn.Linear(n_ch, wt)
        self.t_pos = nn.Parameter(torch.zeros(1, T, wt))

        t_layer = nn.TransformerEncoderLayer(
            wt,
            4,
            2 * wt,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.t_enc = nn.TransformerEncoder(
            t_layer,
            1,
            enable_nested_tensor=False,
        )

        self.t_norm = nn.LayerNorm(wt)
        self.t_proj = nn.Linear(wt, d)
        self.t_emb = nn.Parameter(torch.randn(d) * 0.02)

        self.w_sh = nn.Parameter(
            torch.randn(n_shared, d) * 0.1
        )
        self.b_sh = nn.Parameter(
            torch.zeros(n_shared, d)
        )
        self.w_pk = nn.Parameter(
            torch.randn(n_pack, d) * 0.1
        )
        self.b_pk = nn.Parameter(
            torch.zeros(n_pack, d)
        )

        self.cls = nn.Parameter(torch.zeros(1, 1, d))

        layer = nn.TransformerEncoderLayer(
            d,
            heads,
            2 * d,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(
            layer,
            layers,
            enable_nested_tensor=False,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2),
        )

    def feat(self, seq, f_sh, f_pk, ch, m_sh, m_pk):
        B = seq.shape[0]

        x = seq * ch.unsqueeze(1).to(seq.dtype)
        h = self.t_enc(self.t_in(x) + self.t_pos)
        st = (
            self.t_proj(self.t_norm(h.mean(1)))
            + self.t_emb
        )

        tok = torch.cat(
            [
                self.cls.expand(B, -1, -1),
                st.unsqueeze(1),
                f_sh.unsqueeze(-1) * self.w_sh + self.b_sh,
                f_pk.unsqueeze(-1) * self.w_pk + self.b_pk,
            ],
            dim=1,
        )

        ones = torch.ones(
            B,
            1,
            dtype=torch.bool,
            device=seq.device,
        )
        present = torch.cat(
            [ones, ones, m_sh, m_pk],
            dim=1,
        )

        return self.enc(
            tok,
            src_key_padding_mask=~present,
        )[:, 0]

    def forward(self, seq, f_sh, f_pk, ch, m_sh, m_pk):
        o = self.head(
            self.feat(seq, f_sh, f_pk, ch, m_sh, m_pk)
        )
        return o[:, 0], o[:, 1].clamp(-6.0, 3.0)


def _is_pp_transformer(kind):
    return kind.startswith("PP")


_PP_DIM_CACHE = {}


def _pp_dim(n_pack, target=73922):
    if n_pack not in _PP_DIM_CACHE:
        best = None

        for dd in range(32, 129, 4):
            model = SnippetPhysicsGuidedTransformer(n_pack=n_pack, d=dd)
            n_params = sum(
                p.numel() for p in model.parameters()
            )
            distance = abs(n_params - target)

            if best is None or distance < best[0]:
                best = (distance, dd, n_params)

            del model

        _PP_DIM_CACHE[n_pack] = best[1]

        print(
            f"PP: n_pack={n_pack}, "
            f"d={best[1]}, parameters={best[2]}",
            flush=True,
        )

    return _PP_DIM_CACHE[n_pack]


if "PINN_W" not in globals():
    PINN_W = 0.03

assert abs(float(PINN_W) - 0.03) < 1e-12

_RHO_I = SHARED.index("rho")


def _phys_loss(mu, f_sh, m_sh):
    ok = m_sh[:, _RHO_I]

    if int(ok.sum()) < 8:
        return mu.sum() * 0.0

    a = mu[ok]
    b = f_sh[ok, _RHO_I]

    a = a - a.mean()
    b = b - b.mean()

    return 1.0 - (a * b).sum() / (
        a.norm() * b.norm() + 1e-8
    )


# Preserve existing implementations for all non-PP models.
if "_PP_BASE_MK" not in globals():
    _PP_BASE_MK = _mk

if "_PP_BASE_FEAT" not in globals():
    _PP_BASE_FEAT = _feat

if "_PP_BASE_SUP" not in globals():
    _PP_BASE_SUP = _sup

if "_PP_BASE_PREDICT" not in globals():
    _PP_BASE_PREDICT = _predict


def _mk(kind, n_pack):
    if _is_pp_transformer(kind):
        return SnippetPhysicsGuidedTransformer(
            n_pack=n_pack,
            d=_pp_dim(n_pack),
        ).to(dev)

    return _PP_BASE_MK(kind, n_pack)


def _feat(kind, m, d, idx):
    if not _is_pp_transformer(kind):
        return _PP_BASE_FEAT(kind, m, d, idx)

    ch, m_sh, m_pk = _masks(d, idx)

    z = m.feat(
        d["seq"][idx],
        d["f_sh"][idx],
        d["f_pk"][idx],
        ch,
        m_sh,
        m_pk,
    )

    o = m.head(z)
    mu = o[:, 0]
    lv = o[:, 1].clamp(-6.0, 3.0)

    if kind != "PP/noPL":
        physics = _phys_loss(
            mu,
            d["f_sh"][idx],
            m_sh,
        ).expand_as(mu)

        lv = torch.stack([lv, physics], dim=1)

    return z, mu, lv


def _sup(kind, mu, lv, y):
    if not _is_pp_transformer(kind):
        return _PP_BASE_SUP(kind, mu, lv, y)

    if lv.dim() == 2:
        return (
            _nll(mu, lv[:, 0], y)
            + PINN_W * lv[:, 1].mean()
        )

    return _nll(mu, lv, y)


def _predict(kind, m, d, bs=1024):
    if _is_pp_transformer(kind):
        return predict_transformer(m, d, bs=bs)[0]

    return _PP_BASE_PREDICT(kind, m, d)
