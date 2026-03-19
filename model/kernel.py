import triton.language as tl
import torch
import triton


@triton.jit
def lr_activation_triton_(x):
    return tl.sigmoid(x)

@triton.jit
def dc_activation_triton_(x):
    t = tl.where(x > 0, x, 0)
    return 2. / (tl.exp(t) + tl.exp(-t))

@triton.jit
def dlr_activation_triton_(x, y):
    return y * (1 - y)

@triton.jit
def ddc_activation_triton_(x, y):
    return tl.where(x > 0, -y * tl.sqrt(1 - y * y), 0.0)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8, 16]
        for num_stages in [2, 3, 4]
    ],
    key=[]
)
@triton.jit
def general_mdp_fwd_kernel(
    q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, lr_m_ptr, dc_m_ptr, w_lr_ptr, b_lr_ptr, w_dc_ptr, b_dc_ptr, w_ptr,
    o_ptr,
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, d: tl.constexpr,
    RECALL_FIRST: tl.constexpr,
    OUTPUT_FINAL: tl.constexpr,
):
    '''
    b_dc, b_lr: [B, H, T]
    '''
    b_id = tl.program_id(0)
    h_id = tl.program_id(1)

    k_offset = tl.arange(0, d)
    v_offset = tl.arange(0, d)
    w_offset = k_offset[:, None] * d + v_offset

    w_base_ptr = w_ptr + b_id * H * d * d + h_id * d * d + w_offset
    q_base_ptr = q_ptr + b_id * H * T * d + h_id * T * d + k_offset
    k_base_ptr = k_ptr + b_id * H * T * d + h_id * T * d + k_offset
    v_base_ptr = v_ptr + b_id * H * T * d + h_id * T * d + v_offset
    a_base_ptr = a_ptr + b_id * H * T * d + h_id * T * d + k_offset
    b_base_ptr = b_ptr + b_id * H * T * d + h_id * T * d + k_offset

    o_base_ptr = o_ptr + b_id * H * T * d + h_id * T * d + v_offset

    dc_m_base_ptr = dc_m_ptr + b_id * H * T * d + h_id * T * d + k_offset
    lr_m_base_ptr = lr_m_ptr + b_id * H * T * d + h_id * T * d + k_offset

    w_lr_base_ptr = w_lr_ptr + h_id * d + v_offset
    w_dc_base_ptr = w_dc_ptr + h_id * d + v_offset
    b_lr_base_ptr = b_lr_ptr + b_id * H * T + h_id * T
    b_dc_base_ptr = b_dc_ptr + b_id * H * T + h_id * T

    w_lr = tl.load(w_lr_base_ptr)
    w_dc = tl.load(w_dc_base_ptr)
    w = tl.load(w_base_ptr)
    for t in range(T):
        q = tl.load(q_base_ptr)
        k = tl.load(k_base_ptr)
        v = tl.load(v_base_ptr)
        a = tl.load(a_base_ptr)
        b = tl.load(b_base_ptr)

        dc_m = tl.load(dc_m_base_ptr)
        lr_m = tl.load(lr_m_base_ptr)
        b_dc = tl.load(b_dc_base_ptr)
        b_lr = tl.load(b_lr_base_ptr)

        dc_r = tl.sum(dc_m[:, None] * w, axis=0)
        lr_r = tl.sum(lr_m[:, None] * w, axis=0)
        dc = tl.sum(dc_r * w_dc) + b_dc
        lr = tl.sum(lr_r * w_lr) + b_lr
        dc = dc_activation_triton_(dc)
        lr = lr_activation_triton_(lr)

        if RECALL_FIRST:
            o = tl.sum(q[:, None] * w, axis=0)

        ha = tl.sum(a[:, None] * w, axis=0)
        dw = k[:, None] * v[None, :]
        dw -= b[:, None] * ha[None, :]

        w = dc * w + lr * dw

        if not RECALL_FIRST:
            o = tl.sum(q[:, None] * w, axis=0)

        tl.store(o_base_ptr, o)

        q_base_ptr += d
        k_base_ptr += d
        v_base_ptr += d
        a_base_ptr += d
        b_base_ptr += d

        dc_m_base_ptr += d
        lr_m_base_ptr += d
        b_dc_base_ptr += 1
        b_lr_base_ptr += 1

        o_base_ptr += d

    if OUTPUT_FINAL:
        tl.store(w_base_ptr, w)


def general_mdp_fwd_triton(q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o, B, T, H, d, recall_first, output_final_state):
    general_mdp_fwd_kernel[(B, H)](q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o, B, T, H, d, recall_first, output_final_state)
    torch.cuda.synchronize()
    if output_final_state:
        return o, w
    return o, None


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8, 16]
        for num_stages in [2, 3, 4]
    ],
    key=[]
)
@triton.jit
def general_mdp_bwd_recompute_kernel(
    q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, lr_m_ptr, dc_m_ptr, w_lr_ptr, b_lr_ptr, w_dc_ptr, b_dc_ptr, w_ptr, # [input] inputs of forward pass
    wts_ptr, dws_ptr, lr_ptr, dc_ptr, preact_lr_ptr, preact_dc_ptr, ha_ptr, dc_r_ptr, lr_r_ptr,           # [output] variable cached for backward pass
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, d: tl.constexpr,
    RECALL_FIRST: tl.constexpr
):
    '''
    wts_ptr: [B, H, T+1, K, V]
    dws_ptr: [B, H, T, K, V]
    dc_ptr, preact_lr_ptr, preact_dc_ptr, ha_ptr, dc_r_ptr, lr_r_ptr: just as `general_mdp_bwd_pytorch`,
    but with `.transpose(1, 2)`
    '''
    b_id = tl.program_id(0)
    h_id = tl.program_id(1)

    k_offset = tl.arange(0, d)
    v_offset = tl.arange(0, d)
    w_offset = k_offset[:, None] * d + v_offset

    w_base_ptr = w_ptr + b_id * H * d * d + h_id * d * d + w_offset
    k_base_ptr = k_ptr + b_id * H * T * d + h_id * T * d + k_offset
    v_base_ptr = v_ptr + b_id * H * T * d + h_id * T * d + v_offset
    a_base_ptr = a_ptr + b_id * H * T * d + h_id * T * d + k_offset
    b_base_ptr = b_ptr + b_id * H * T * d + h_id * T * d + k_offset

    dc_m_base_ptr = dc_m_ptr + b_id * H * T * d + h_id * T * d + k_offset
    lr_m_base_ptr = lr_m_ptr + b_id * H * T * d + h_id * T * d + k_offset

    w_lr_base_ptr = w_lr_ptr + h_id * d + v_offset
    w_dc_base_ptr = w_dc_ptr + h_id * d + v_offset
    b_lr_base_ptr = b_lr_ptr + b_id * H * T + h_id * T
    b_dc_base_ptr = b_dc_ptr + b_id * H * T + h_id * T

    # new store tensors
    wts_base_ptr = wts_ptr + b_id * H * (T+1) * d * d + h_id * (T+1) * d * d + w_offset
    dws_base_ptr = dws_ptr + b_id * H * T * d * d + h_id * T * d * d + w_offset
    lr_base_ptr = lr_ptr + b_id * H * T + h_id * T
    dc_base_ptr = dc_ptr + b_id * H * T + h_id * T
    preact_lr_base_ptr = preact_lr_ptr + b_id * H * T + h_id * T
    preact_dc_base_ptr = preact_dc_ptr + b_id * H * T + h_id * T
    ha_base_ptr = ha_ptr + b_id * H * T * d + h_id * T * d + v_offset
    dc_r_base_ptr = dc_r_ptr + b_id * H * T * d + h_id * T * d + v_offset
    lr_r_base_ptr = lr_r_ptr + b_id * H * T * d + h_id * T * d + v_offset

    w_lr = tl.load(w_lr_base_ptr)
    w_dc = tl.load(w_dc_base_ptr)
    w = tl.load(w_base_ptr)

    tl.store(wts_base_ptr, w)
    wts_base_ptr += d * d
    for t in range(T):
        k = tl.load(k_base_ptr)
        v = tl.load(v_base_ptr)
        a = tl.load(a_base_ptr)
        b = tl.load(b_base_ptr)

        dc_m = tl.load(dc_m_base_ptr)
        lr_m = tl.load(lr_m_base_ptr)
        b_dc = tl.load(b_dc_base_ptr)
        b_lr = tl.load(b_lr_base_ptr)

        dc_r = tl.sum(dc_m[:, None] * w, axis=0)
        lr_r = tl.sum(lr_m[:, None] * w, axis=0)
        preact_dc = tl.sum(dc_r * w_dc) + b_dc
        preact_lr = tl.sum(lr_r * w_lr) + b_lr
        dc = dc_activation_triton_(preact_dc)
        lr = lr_activation_triton_(preact_lr)

        ha = tl.sum(a[:, None] * w, axis=0)
        dw = k[:, None] * v[None, :]
        dw -= b[:, None] * ha[None, :]

        w = dc * w + lr * dw

        tl.store(dc_r_base_ptr, dc_r)
        tl.store(lr_r_base_ptr, lr_r)
        tl.store(ha_base_ptr, ha)
        tl.store(preact_dc_base_ptr, preact_dc)
        tl.store(preact_lr_base_ptr, preact_lr)
        tl.store(lr_base_ptr, lr)
        tl.store(dc_base_ptr, dc)
        tl.store(dws_base_ptr, dw)
        tl.store(wts_base_ptr, w)

        k_base_ptr += d
        v_base_ptr += d
        a_base_ptr += d
        b_base_ptr += d

        dc_m_base_ptr += d
        lr_m_base_ptr += d
        b_dc_base_ptr += 1
        b_lr_base_ptr += 1

        dc_r_base_ptr += d
        lr_r_base_ptr += d
        ha_base_ptr += d
        preact_dc_base_ptr += 1
        preact_lr_base_ptr += 1
        lr_base_ptr += 1
        dc_base_ptr += 1
        dws_base_ptr += d * d
        wts_base_ptr += d * d


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8, 16]
        for num_stages in [2, 3, 4]
    ],
    key=[]
)
@triton.jit
def general_mdp_bwd_reverse_state_kernel(
    q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, lr_m_ptr, dc_m_ptr, w_lr_ptr, b_lr_ptr, w_dc_ptr, b_dc_ptr, w_ptr, # [input] inputs of forward pass
    wts_ptr, dws_ptr, lr_ptr, dc_ptr, preact_lr_ptr, preact_dc_ptr, ha_ptr, dc_r_ptr, lr_r_ptr,           # [input] forward internal variable cached from recompute pass
    do_ptr,                                                                                               # dws_ptr is reused for dwts
    dpre_lr_ptr, dpre_dc_ptr,                                                                             # [output] backward internal variable cached for next passes
    dw_init_ptr,                                                                                          # [output] gradient for initial state
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, d: tl.constexpr,
    RECALL_FIRST: tl.constexpr
):
    b_id = tl.program_id(0)
    h_id = tl.program_id(1)

    k_offset = tl.arange(0, d)
    v_offset = tl.arange(0, d)
    w_offset = k_offset[:, None] * d + v_offset

    q_base_ptr = q_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + k_offset
    k_base_ptr = k_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + k_offset
    a_base_ptr = a_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + k_offset
    b_base_ptr = b_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + k_offset
    v_base_ptr = v_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + v_offset
    ha_base_ptr = ha_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + v_offset
    do_base_ptr = do_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + v_offset
    dc_m_base_ptr = dc_m_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + v_offset
    lr_m_base_ptr = lr_m_ptr + b_id * H * T * d + h_id * T * d + (T - 1) * d + v_offset
    lr_base_ptr = lr_ptr + b_id * H * T + h_id * T + (T - 1)
    dc_base_ptr = dc_ptr + b_id * H * T + h_id * T + (T - 1)
    preact_lr_base_ptr = preact_lr_ptr + b_id * H * T + h_id * T + (T - 1)
    preact_dc_base_ptr = preact_dc_ptr + b_id * H * T + h_id * T + (T - 1)
    w_lr_base_ptr = w_lr_ptr + h_id * d + v_offset
    w_dc_base_ptr = w_dc_ptr + h_id * d + v_offset
    wts_base_ptr = wts_ptr + b_id * H * (T+1) * d * d + h_id * (T+1) * d * d + T * d * d + w_offset
    dws_base_ptr = dws_ptr + b_id * H * T * d * d + h_id * T * d * d + (T - 1) * d * d + w_offset

    dpre_lr_base_ptr = dpre_lr_ptr + b_id * H * T + h_id * T + (T - 1)
    dpre_dc_base_ptr = dpre_dc_ptr + b_id * H * T + h_id * T + (T - 1)

    dw_init_base_ptr = dw_init_ptr + b_id * H * d * d + h_id * d * d + w_offset

    w_lr = tl.load(w_lr_base_ptr)
    w_dc = tl.load(w_dc_base_ptr)

    if RECALL_FIRST:
        ds = tl.zeros((d, d), dtype=tl.float32)
        wts_base_ptr -= d * d
    else:
        q = tl.load(q_base_ptr)
        do = tl.load(do_base_ptr)
        wts = tl.load(wts_base_ptr)
        ds = q[:, None] * do[None, :]

    for t in range(T-1, -1, -1):

        if RECALL_FIRST:
            wts = tl.load(wts_base_ptr)
            do = tl.load(do_base_ptr)
            q = tl.load(q_base_ptr)

        dws = tl.load(dws_base_ptr)
        lr = tl.load(lr_base_ptr)
        dc = tl.load(dc_base_ptr)
        a = tl.load(a_base_ptr)
        b = tl.load(b_base_ptr)
        dc_m = tl.load(dc_m_base_ptr)
        lr_m = tl.load(lr_m_base_ptr)
        preact_lr = tl.load(preact_lr_base_ptr)
        preact_dc = tl.load(preact_dc_base_ptr)

        wts_base_ptr -= d * d
        if not RECALL_FIRST:
            wts = tl.load(wts_base_ptr)

        _ds = lr * ds
        dha = -tl.sum(b[:, None] * _ds, axis=0)
        dlr = tl.sum(dws * ds)
        ddc = tl.sum(wts * ds)
        dpre_lr = dlr * dlr_activation_triton_(preact_lr, lr)
        dpre_dc = ddc * ddc_activation_triton_(preact_dc, dc)
        do_prelr = dpre_lr * w_lr
        do_predc = dpre_dc * w_dc

        ds = dc * ds + a[:, None] * dha[None, :] + dc_m[:, None] * do_predc[None, :] + lr_m[:, None] * do_prelr[None, :]
        
        do_base_ptr -= d
        q_base_ptr -= d
        if not RECALL_FIRST:
            if t == 0:
                do = tl.zeros_like(do)
                q = tl.zeros_like(q)
            else:   
                do = tl.load(do_base_ptr)
                q = tl.load(q_base_ptr)
        
        ds += q[:, None] * do[None, :]

        tl.store(dpre_lr_base_ptr, dpre_lr)
        tl.store(dpre_dc_base_ptr, dpre_dc)
        tl.store(dws_base_ptr, _ds)

        dws_base_ptr -= d * d
        lr_base_ptr -= 1
        dc_base_ptr -= 1
        k_base_ptr -= d
        a_base_ptr -= d
        b_base_ptr -= d
        v_base_ptr -= d
        dc_m_base_ptr -= d
        lr_m_base_ptr -= d
        ha_base_ptr -= d
        preact_lr_base_ptr -= 1
        preact_dc_base_ptr -= 1

        dpre_lr_base_ptr -= 1
        dpre_dc_base_ptr -= 1

    tl.store(dw_init_base_ptr, ds)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8, 16]
        for num_stages in [2, 3, 4]
    ],
    key=[]
)
@triton.jit
def general_mdp_bwd_reverse_prepare_kernel(
    b_ptr, dwts_ptr, dpre_lr_ptr, dpre_dc_ptr, w_lr_ptr, w_dc_ptr,    # [input] cached fwd & bwd variable from previous passes
    do_prelr_ptr, do_predc_ptr, dha_ptr,                              # [output] cached bwd variable for next passes
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, d: tl.constexpr,
):
    b_id = tl.program_id(0)
    h_id = tl.program_id(1)

    k_offset = tl.arange(0, d)
    v_offset = tl.arange(0, d)
    w_offset = k_offset[:, None] * d + v_offset

    b_base_ptr = b_ptr + b_id * H * T * d + h_id * T * d + k_offset
    dwts_base_ptr = dwts_ptr + b_id * H * T * d * d + h_id * T * d * d + w_offset
    dpre_lr_base_ptr = dpre_lr_ptr + b_id * H * T + h_id * T
    dpre_dc_base_ptr = dpre_dc_ptr + b_id * H * T + h_id * T
    w_lr_base_ptr = w_lr_ptr + h_id * d + v_offset
    w_dc_base_ptr = w_dc_ptr + h_id * d + v_offset

    do_prelr_base_ptr = do_prelr_ptr + b_id * H * T * d + h_id * T * d + v_offset
    do_predc_base_ptr = do_predc_ptr + b_id * H * T * d + h_id * T * d + v_offset
    dha_base_ptr = dha_ptr + b_id * H * T * d + h_id * T * d + v_offset

    w_lr = tl.load(w_lr_base_ptr)
    w_dc = tl.load(w_dc_base_ptr)
    for t in range(T):

        b = tl.load(b_base_ptr)
        _ds = tl.load(dwts_base_ptr)
        dpre_lr = tl.load(dpre_lr_base_ptr)
        dpre_dc = tl.load(dpre_dc_base_ptr)

        dha = -tl.sum(b[:, None] * _ds, axis=0)
        do_prelr = dpre_lr * w_lr
        do_predc = dpre_dc * w_dc

        tl.store(do_prelr_base_ptr, do_prelr)
        tl.store(do_predc_base_ptr, do_predc)
        tl.store(dha_base_ptr, dha)

        b_base_ptr += d
        dwts_base_ptr += d * d
        dpre_lr_base_ptr += 1
        dpre_dc_base_ptr += 1
        do_prelr_base_ptr += d
        do_predc_base_ptr += d
        dha_base_ptr += d


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8, 16]
        for num_stages in [2, 3, 4]
    ],
    key=[]
)
@triton.jit
def general_mdp_bwd_reverse_grad_kernel(
    k_ptr, v_ptr, wts_ptr, dwts_ptr, ha_ptr, do_ptr, dha_ptr, do_prelr_ptr, do_predc_ptr,   # [input]
    dq_ptr, dk_ptr, dv_ptr, da_ptr, db_ptr, dlr_m_ptr, ddc_m_ptr,                           # [output] grad for most inputs
    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, d: tl.constexpr,
    RECALL_FIRST: tl.constexpr
):
    b_id = tl.program_id(0)
    h_id = tl.program_id(1)

    k_offset = tl.arange(0, d)
    v_offset = tl.arange(0, d)
    w_offset = k_offset[:, None] * d + v_offset

    k_base_ptr = k_ptr + b_id * H * T * d + h_id * T * d + k_offset
    v_base_ptr = v_ptr + b_id * H * T * d + h_id * T * d + v_offset
    wts_base_ptr = wts_ptr + b_id * H * (T+1) * d * d + h_id * (T+1) * d * d + w_offset
    dwts_base_ptr = dwts_ptr + b_id * H * T * d * d + h_id * T * d * d + w_offset
    ha_base_ptr = ha_ptr + b_id * H * T * d + h_id * T * d + v_offset
    do_base_ptr = do_ptr + b_id * H * T * d + h_id * T * d + v_offset
    dha_base_ptr = dha_ptr + b_id * H * T * d + h_id * T * d + v_offset
    do_prelr_base_ptr = do_prelr_ptr + b_id * H * T * d + h_id * T * d + v_offset
    do_predc_base_ptr = do_predc_ptr + b_id * H * T * d + h_id * T * d + v_offset

    dq_base_ptr = dq_ptr + b_id * H * T * d + h_id * T * d + k_offset
    dk_base_ptr = dk_ptr + b_id * H * T * d + h_id * T * d + k_offset
    da_base_ptr = da_ptr + b_id * H * T * d + h_id * T * d + k_offset
    db_base_ptr = db_ptr + b_id * H * T * d + h_id * T * d + k_offset
    dv_base_ptr = dv_ptr + b_id * H * T * d + h_id * T * d + v_offset
    dlr_m_base_ptr = dlr_m_ptr + b_id * H * T * d + h_id * T * d + v_offset
    ddc_m_base_ptr = ddc_m_ptr + b_id * H * T * d + h_id * T * d + v_offset

    if not RECALL_FIRST:
        wts = tl.load(wts_base_ptr)

    for t in range(T):

        if RECALL_FIRST:
            wts = tl.load(wts_base_ptr)

        k = tl.load(k_base_ptr)
        v = tl.load(v_base_ptr)
        ha = tl.load(ha_base_ptr)
        dha = tl.load(dha_base_ptr)
        _ds = tl.load(dwts_base_ptr)
        do = tl.load(do_base_ptr)
        do_prelr = tl.load(do_prelr_base_ptr)
        do_predc = tl.load(do_predc_base_ptr)

        dk = tl.sum(v[:, None] * _ds.trans(), axis=0)
        dv = tl.sum(k[:, None] * _ds, axis=0)
        da = tl.sum(dha[:, None] * wts.trans(), axis=0)
        db = -tl.sum(ha[:, None] * _ds.trans(), axis=0)
        dlr_m = tl.sum(do_prelr[:, None] * wts.trans(), axis=0)
        ddc_m = tl.sum(do_predc[:, None] * wts.trans(), axis=0)

        wts_base_ptr += d * d
        if not RECALL_FIRST:
            wts = tl.load(wts_base_ptr)

        dq = tl.sum(do[:, None] * wts.trans(), axis=0)

        tl.store(dq_base_ptr, dq)
        tl.store(dk_base_ptr, dk)
        tl.store(dv_base_ptr, dv)
        tl.store(da_base_ptr, da)
        tl.store(db_base_ptr, db)
        tl.store(dlr_m_base_ptr, dlr_m)
        tl.store(ddc_m_base_ptr, ddc_m)

        k_base_ptr += d
        v_base_ptr += d
        ha_base_ptr += d
        dha_base_ptr += d
        dwts_base_ptr += d * d
        do_prelr_base_ptr += d
        do_predc_base_ptr += d

        do_base_ptr += d
        dq_base_ptr += d
        dk_base_ptr += d
        dv_base_ptr += d
        da_base_ptr += d
        db_base_ptr += d
        dlr_m_base_ptr += d
        ddc_m_base_ptr += d

def general_mdp_bwd_triton(do, q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o,
                            dq, dk, dv, da, db, dlr_m, ddc_m,
                            B, T, H, d, recall_first):
    
    # 1. forward (without output): get internal states
    wts = torch.empty((B, H, T+1, d, d), device=q.device)
    dws = torch.empty((B, H, T, d, d), device=q.device)
    lr = torch.empty((B, H, T), device=q.device)
    dc = torch.empty((B, H, T), device=q.device)
    preact_lr = torch.empty((B, H, T), device=q.device)
    preact_dc = torch.empty((B, H, T), device=q.device)
    ha = torch.empty((B, H, T, d), device=q.device)
    dc_r = torch.empty_like(dc_m)
    lr_r = torch.empty_like(lr_m)

    general_mdp_bwd_recompute_kernel[(B, H)](
        q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc,
        w, wts, dws, lr, dc, preact_lr, preact_dc, ha, dc_r, lr_r,
        B, T, H, d, recall_first
    )
    torch.cuda.synchronize()

    # 2. backward: get the gradients of internal states
    dpre_lr = torch.empty_like(lr)
    dpre_dc = torch.empty_like(dc)
    dw_init = torch.empty((B, H, d, d), device=q.device)

    general_mdp_bwd_reverse_state_kernel[(B, H)](
        q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w,
        wts, dws, lr, dc, preact_lr, preact_dc, ha, dc_r, lr_r,
        do,
        dpre_lr, dpre_dc,
        dw_init,
        B, T, H, d, recall_first
    )
    torch.cuda.synchronize()

    # 3. backward: get necessary backward variable
    dwts = dws
    dha = torch.empty_like(ha)
    do_prelr = torch.empty_like(lr_r)
    do_predc = torch.empty_like(dc_r)

    general_mdp_bwd_reverse_prepare_kernel[(B, H)](
        b, dwts, dpre_lr, dpre_dc, w_lr, w_dc,
        do_prelr, do_predc, dha,
        B, T, H, d
    )
    torch.cuda.synchronize()

    # 4. backward: get gradient for inputs
    general_mdp_bwd_reverse_grad_kernel[(B, H)](
        k, v, wts, dwts, ha, do, dha, do_prelr, do_predc,
        dq, dk, dv, da, db, dlr_m, ddc_m,
        B, T, H, d, recall_first
    )
    torch.cuda.synchronize()

    # 4. backward (matrix form): get gradients for lr and dc mapping
    dw_lr = torch.einsum('bhtd,bht->hd', lr_r, dpre_lr)
    dw_dc = torch.einsum('bhtd,bht->hd', dc_r, dpre_dc)
    db_lr = dpre_lr
    db_dc = dpre_dc

    return dw_lr, db_lr, dw_dc, db_dc, dw_init

class GeneralMdpTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_origin, v, a, b, lr_m_origin, dc_m, w_lr, b_lr, w_dc, b_dc, w, o, B, T, H, d, recall_first, output_final_state):
        w_init = w.clone()
        q = q.transpose(1, 2).contiguous()
        k = k_origin.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        a = a.transpose(1, 2).contiguous()
        if b is k_origin:
            b = k
        else:
            b = b.transpose(1, 2).contiguous()
        o = o.transpose(1, 2).contiguous()
        lr_m = lr_m_origin.transpose(1, 2).contiguous()
        if dc_m is lr_m_origin:
            dc_m = lr_m
        else:
            dc_m = dc_m.transpose(1, 2).contiguous()
        b_lr = b_lr.transpose(1, 2).contiguous()
        b_dc = b_dc.transpose(1, 2).contiguous()
        o, m = general_mdp_fwd_triton(q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o, B, T, H, d, recall_first, output_final_state)
        o = o.transpose(1, 2).contiguous()
        ctx.save_for_backward(q, k, v, a, b, o, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w_init)
        ctx.B, ctx.T, ctx.H, ctx.d, ctx.recall_first = B, T, H, d, recall_first
        return o, m

    @staticmethod
    def backward(ctx, do, m):
        B, T, H, d, recall_first = ctx.B, ctx.T, ctx.H, ctx.d, ctx.recall_first
        q, k, v, a, b, o, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w = ctx.saved_tensors
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        da = torch.empty_like(a)
        db = torch.empty_like(b)
        dlr_m = torch.empty_like(lr_m)
        ddc_m = torch.empty_like(dc_m)
        do = do.transpose(1, 2).contiguous()
        dw_lr, db_lr, dw_dc, db_dc, dw = general_mdp_bwd_triton(do, q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o,
                                                                dq, dk, dv, da, db, dlr_m, ddc_m, B, T, H, d, recall_first)
        dq = dq.transpose(1, 2).contiguous()
        dk = dk.transpose(1, 2).contiguous()
        dv = dv.transpose(1, 2).contiguous()
        da = da.transpose(1, 2).contiguous()
        db = db.transpose(1, 2).contiguous()
        dlr_m = dlr_m.transpose(1, 2).contiguous()
        ddc_m = ddc_m.transpose(1, 2).contiguous()
        db_lr = db_lr.transpose(1, 2).contiguous()
        db_dc = db_dc.transpose(1, 2).contiguous()
        return dq, dk, dv, da, db, dlr_m, ddc_m, dw_lr, db_lr, dw_dc, db_dc, dw, None, None, None, None, None, None, None

def general_mdp_triton(q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o, B, T, H, d, recall_first, output_final_state=False):
    return GeneralMdpTriton.apply(q, k, v, a, b, lr_m, dc_m, w_lr, b_lr, w_dc, b_dc, w, o, B, T, H, d, recall_first, output_final_state)
