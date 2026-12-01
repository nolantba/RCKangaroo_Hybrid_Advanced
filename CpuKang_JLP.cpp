// JLP-Inspired CPU Kangaroo Implementation for RC-Kangaroo-Hybrid
// Optimizations based on JeanLucPons' Kangaroo CPU engine
// Maintains compatibility with RC's DP format and infrastructure

#include <iostream>
#include <cstring>
#include "CpuKang.h"
#include "defs.h"
#include "utils.h"

extern Ec ec;
extern EcPoint g_G;
extern EcPoint Pnt_HalfRange;
extern EcPoint Pnt_NegHalfRange;
extern EcInt Int_TameOffset;
extern bool gGenMode;
extern volatile bool gSolved;

void AddPointsToList(u32* data, int pnt_cnt, u64 ops_cnt);

// ============================================================================
// JLP-Style Optimized CPU Execution
// ============================================================================

void RCCpuKang::Execute_JLP()
{
    u64 last_stats_time = GetTickCount64();
    u64 ops_at_last_stats = 0;

    // JLP optimization: Use larger work chunks
    const int LARGE_BATCH = 10000;  // Much larger than RC's 100!
    const int DP_CHECK_INTERVAL = 100;  // Check for DPs every N kangaroos

    int current_kang = 0;  // Round-robin starting point

    while (!StopFlag && !gSolved)
    {
        // Process kangaroos in cyclic fashion (JLP style)
        for (int batch = 0; batch < DP_CHECK_INTERVAL && !StopFlag && !gSolved; batch++)
        {
            // Cyclic kangaroo selection (better than sequential)
            int kang_idx = current_kang;
            current_kang = (current_kang + 1) % KangCnt;

            TCpuKang* kang = &Kangaroos[kang_idx];

            // ================================================================
            // Inner loop: Process LARGE_BATCH steps WITHOUT overhead
            // ================================================================
            for (int step = 0; step < LARGE_BATCH; step++)
            {
                // Select jump based on x-coordinate (standard kangaroo method)
                u32 jmp_idx = (u32)(kang->point.x.data[0]) & JMP_MASK;
                EcJMP* jump = &EcJumps1[jmp_idx];

                // EC point addition
                kang->point = ec.AddPoints(kang->point, jump->p);
                kang->dist.Add(jump->dist);
            }

            TotalOps += LARGE_BATCH;

            // ================================================================
            // Check if distinguished point (only after full batch)
            // ================================================================
            if (IsDistinguishedPoint(kang->point.x))
            {
                // Format: 12 bytes X + 4 bytes padding + 22 bytes dist + 2 bytes type
                u8* dp_rec = (u8*)&DPBuffer[DPBufferIndex * (GPU_DP_SIZE / 4)];

                // Copy x-coordinate (first 12 bytes)
                memcpy(dp_rec, &kang->point.x.data[0], 12);

                // Padding (4 bytes)
                memset(dp_rec + 12, 0, 4);

                // Copy distance (22 bytes)
                memcpy(dp_rec + 16, &kang->dist.data[0], 22);

                // Type (wild = WILD1)
                dp_rec[38] = WILD1;
                dp_rec[39] = 0;

                DPBufferIndex++;

                // Reseed this kangaroo as new wild
                InitializeWildKangaroo(kang_idx);
            }

            // Flush DP buffer if full
            if (DPBufferIndex >= 256)
            {
                FlushDPBuffer();
            }
        }

        // ====================================================================
        // Update statistics (less frequently than RC's original)
        // ====================================================================
        u64 now = GetTickCount64();
        if (now - last_stats_time >= 1000)
        {
            u64 ops_delta = TotalOps - ops_at_last_stats;
            int speed_kkeys = (int)(ops_delta / 1000);

            SpeedStats[cur_stats_ind] = speed_kkeys;
            cur_stats_ind = (cur_stats_ind + 1) % CPU_STATS_WND_SIZE;

            last_stats_time = now;
            ops_at_last_stats = TotalOps;

            // Periodic DP flush
            FlushDPBuffer();
        }
    }

    // Final flush
    FlushDPBuffer();
}

// ============================================================================
// Batch-inversion execution — Montgomery trick across all KangCnt kangaroos
//
// One step for all 1024 kangaroos per round, one InvModP per round instead
// of 1024.  Cost per round: 1 InvModP + ~5*N MulModP  vs  N InvModP naive.
// Pre-allocated scratch avoids per-step heap traffic.
// ============================================================================

#ifdef __AVX2__
#include "Ec_AVX2.h"
#endif

void RCCpuKang::Execute_BatchInv()
{
    u64 last_stats_time = GetTickCount64();
    u64 ops_at_last_stats = 0;

    const int N = KangCnt; // CPU_KANGS_PER_THREAD = 1024

    // Pre-allocated scratch (reused every step, no per-step heap traffic)
    EcInt* dx       = new EcInt[N];
    EcInt* dy       = new EcInt[N];
    EcInt* prefix   = new EcInt[N];
    u32*   jidx     = new u32[N];
    int*   special  = new int[N];  // 0=general, 1=doubling, 2=inverse pair
    int*   vidx     = new int[N];  // indices of general-case entries

    const int DP_CHECK_ROUNDS = 100;
    int round_count = 0;

    while (!StopFlag && !gSolved)
    {
        // --- Pass 1: compute dx, dy; classify each kangaroo ---
        int valid_cnt = 0;
        for (int i = 0; i < N; i++)
        {
            jidx[i] = (u32)(Kangaroos[i].point.x.data[0]) & JMP_MASK;
            EcPoint& jp = EcJumps1[jidx[i]].p;
            EcPoint& kp = Kangaroos[i].point;

            dx[i] = jp.x;
            dx[i].SubModP(kp.x);  // dx = jp.x - kp.x

            if (dx[i].IsZero())
            {
                dy[i] = jp.y;
                dy[i].SubModP(kp.y);
                special[i] = dy[i].IsZero() ? 1 : 2; // 1=doubling, 2=inverse
            }
            else
            {
                dy[i] = jp.y;
                dy[i].SubModP(kp.y); // dy = jp.y - kp.y
                special[i] = 0;
                vidx[valid_cnt++] = i;
            }
        }

        // --- Batch inversion: one InvModP for all valid entries ---
        if (valid_cnt > 0)
        {
            prefix[0] = dx[vidx[0]];
            for (int j = 1; j < valid_cnt; j++)
            {
                prefix[j] = prefix[j - 1];
                prefix[j].MulModP(dx[vidx[j]]);
            }

            EcInt inv = prefix[valid_cnt - 1];
            inv.InvModP(); // <-- single inversion for entire batch

            for (int j = valid_cnt - 1; j >= 1; j--)
            {
                EcInt inv_j = inv;
                inv_j.MulModP(prefix[j - 1]);    // 1/dx[j]
                inv.MulModP(dx[vidx[j]]);         // inv → 1/prefix[j-1]
                dx[vidx[j]] = inv_j;
            }
            dx[vidx[0]] = inv;
        }

        // --- Pass 2: apply results ---
        for (int i = 0; i < N; i++)
        {
            EcPoint& jp = EcJumps1[jidx[i]].p;
            EcPoint& kp = Kangaroos[i].point;

            if (special[i] == 1)
            {
                Kangaroos[i].point = Ec::DoublePoint(kp);
            }
            else if (special[i] == 2)
            {
                // Inverse pair → identity (probability ~2^-256, nearly impossible)
                Kangaroos[i].point.x.SetZero();
                Kangaroos[i].point.y.SetZero();
            }
            else
            {
                // dx[i] = 1/(jp.x - kp.x),  dy[i] = jp.y - kp.y
                EcInt lambda = dy[i];
                lambda.MulModP(dx[i]);       // λ = dy/dx

                EcInt lam2 = lambda;
                lam2.MulModP(lambda);         // λ²

                EcPoint res;
                res.x = lam2;
                res.x.SubModP(kp.x);
                res.x.SubModP(jp.x);         // x3 = λ² - x1 - x2

                res.y = jp.x;
                res.y.SubModP(res.x);
                res.y.MulModP(lambda);
                res.y.SubModP(jp.y);         // y3 = λ(x2 - x3) - y2

                Kangaroos[i].point = res;
            }

            Kangaroos[i].dist.Add(EcJumps1[jidx[i]].dist);
        }

        TotalOps += N;
        round_count++;

        // --- DP check every DP_CHECK_ROUNDS rounds ---
        if (round_count >= DP_CHECK_ROUNDS)
        {
            round_count = 0;
            for (int i = 0; i < N && !StopFlag && !gSolved; i++)
            {
                if (!IsDistinguishedPoint(Kangaroos[i].point.x))
                    continue;

                u8* dp_rec = (u8*)&DPBuffer[DPBufferIndex * (GPU_DP_SIZE / 4)];
                memcpy(dp_rec,      &Kangaroos[i].point.x.data[0], 12);
                memset(dp_rec + 12, 0, 4);
                memcpy(dp_rec + 16, &Kangaroos[i].dist.data[0], 22);
                memset(dp_rec + 38, 0, 2);
                dp_rec[40] = Kangaroos[i].type;
                memset(dp_rec + 41, 0, 7);
                DPBufferIndex++;

                // Reseed based on type
                u8 t = Kangaroos[i].type;
                if (t == TAME)
                {
                    Kangaroos[i].point = g_G;
                    Kangaroos[i].dist.SetZero();
                }
                else if (t == WILD1)
                {
                    Kangaroos[i].point = PntA;
                    Kangaroos[i].dist.SetZero();
                }
                else
                {
                    Kangaroos[i].point = PntB;
                    Kangaroos[i].dist.SetZero();
                }
                ScatterKangaroo(&Kangaroos[i], i);

                if (DPBufferIndex >= 256)
                    FlushDPBuffer();
            }
        }

        // --- Stats every second ---
        u64 now = GetTickCount64();
        if (now - last_stats_time >= 1000)
        {
            u64 ops_delta = TotalOps - ops_at_last_stats;
            SpeedStats[cur_stats_ind] = (int)(ops_delta / 1000);
            cur_stats_ind = (cur_stats_ind + 1) % CPU_STATS_WND_SIZE;
            last_stats_time = now;
            ops_at_last_stats = TotalOps;
            FlushDPBuffer();
        }
    }

    FlushDPBuffer();

    delete[] dx;
    delete[] dy;
    delete[] prefix;
    delete[] jidx;
    delete[] special;
    delete[] vidx;
}

// ============================================================================
// Alternative: Even more aggressive optimization (JLP extreme)
// ============================================================================

void RCCpuKang::Execute_JLP_Extreme()
{
    u64 last_stats_time = GetTickCount64();
    u64 ops_at_last_stats = 0;

    // Extreme JLP style: Massive batches, minimal overhead
    const int MEGA_BATCH = 50000;  // 50K steps before DP check!

    int kang_idx = 0;

    while (!StopFlag && !gSolved)
    {
        TCpuKang* kang = &Kangaroos[kang_idx];

        // ====================================================================
        // Ultra-tight inner loop (minimal overhead)
        // ====================================================================
        for (int step = 0; step < MEGA_BATCH; step++)
        {
            u32 jmp_idx = (u32)(kang->point.x.data[0]) & JMP_MASK;
            EcJMP* jump = &EcJumps1[jmp_idx];

            kang->point = ec.AddPoints(kang->point, jump->p);
            kang->dist.Add(jump->dist);
        }

        TotalOps += MEGA_BATCH;

        // Check DP
        if (IsDistinguishedPoint(kang->point.x))
        {
            u8* dp_rec = (u8*)&DPBuffer[DPBufferIndex * (GPU_DP_SIZE / 4)];
            memcpy(dp_rec, &kang->point.x.data[0], 12);
            memset(dp_rec + 12, 0, 4);
            memcpy(dp_rec + 16, &kang->dist.data[0], 22);
            dp_rec[38] = WILD1;
            dp_rec[39] = 0;

            DPBufferIndex++;
            InitializeWildKangaroo(kang_idx);
        }

        // Move to next kangaroo (cyclic)
        kang_idx = (kang_idx + 1) % KangCnt;

        // Flush if needed
        if (DPBufferIndex >= 256)
        {
            FlushDPBuffer();
        }

        // Stats update (every second)
        u64 now = GetTickCount64();
        if (now - last_stats_time >= 1000)
        {
            u64 ops_delta = TotalOps - ops_at_last_stats;
            int speed_kkeys = (int)(ops_delta / 1000);

            SpeedStats[cur_stats_ind] = speed_kkeys;
            cur_stats_ind = (cur_stats_ind + 1) % CPU_STATS_WND_SIZE;

            last_stats_time = now;
            ops_at_last_stats = TotalOps;

            FlushDPBuffer();
        }

        // Check stop conditions less frequently
        if ((TotalOps & 0xFFFF) == 0)  // Every 65K ops
        {
            if (StopFlag || gSolved) break;
        }
    }

    FlushDPBuffer();
}
