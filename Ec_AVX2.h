//====================================================================
// AVX2-Optimized Elliptic Curve Arithmetic for secp256k1
// Optimized for Intel Xeon E5-2696 v3 (Haswell) and newer
// Compatible with RC Kangaroo's Ec class
//
// Design note on field arithmetic:
//   AVX2's _mm256_add_epi64 operates on four INDEPENDENT 64-bit lanes
//   with no carry propagation between lanes. A secp256k1 field element
//   is a single 256-bit integer (4 × 64-bit limbs) where each limb's
//   carry must feed into the next limb. Correct 256-bit modular arithmetic
//   cannot be implemented with lane-wise AVX2 intrinsics on a single integer.
//
//   Field operations use EcInt's existing scalar methods, which the compiler
//   auto-vectorises where beneficial under -mavx2 -mfma.
//
//   The real speedup here is AddPoints_Batch: Montgomery's batch inversion
//   replaces n InvModP() calls (each ~100× a MulModP) with one inversion
//   + 3(n-1) multiplications, amortising the dominant cost across a batch.
//====================================================================

#ifndef EC_AVX2_H
#define EC_AVX2_H

#include "defs.h"
#include "Ec.h"

#ifdef __AVX2__

//====================================================================
// Identity helpers
//   EcPoint has no explicit infinity flag; we represent the identity
//   as x==0 && y==0, matching the value returned by EcPoint_Identity().
//====================================================================
static inline bool EcPoint_IsIdentity(const EcPoint& p)
{
    for (int i = 0; i < 4; i++)
        if (p.x.data[i] != 0 || p.y.data[i] != 0) return false;
    return true;
}

static inline EcPoint EcPoint_Identity()
{
    EcPoint r;
    r.x.SetZero();
    r.y.SetZero();
    return r;
}

//====================================================================
// Safe affine point addition
//   Handles: identity inputs, doubling (p1==p2), inverse pairs (p1==-p2).
//====================================================================
static inline EcPoint AddPoints_Safe(EcPoint& p1, EcPoint& p2)
{
    if (EcPoint_IsIdentity(p1)) return p2;
    if (EcPoint_IsIdentity(p2)) return p1;

    EcInt dx = p2.x;
    dx.SubModP(p1.x);

    if (dx.IsZero()) {
        EcInt dy = p2.y;
        dy.SubModP(p1.y);
        return dy.IsZero() ? Ec::DoublePoint(p2) : EcPoint_Identity();
    }

    EcInt dy = p2.y;
    dy.SubModP(p1.y);
    dx.InvModP(); // safe: dx != 0 above

    EcInt lambda = dy;
    lambda.MulModP(dx);
    EcInt lambda2 = lambda;
    lambda2.MulModP(lambda);

    EcPoint res;
    res.x = lambda2;
    res.x.SubModP(p1.x);
    res.x.SubModP(p2.x);
    res.y = p2.x;
    res.y.SubModP(res.x);
    res.y.MulModP(lambda);
    res.y.SubModP(p2.y);
    return res;
}

//====================================================================
// Batch point addition — Montgomery batch inversion trick
//
// Cost vs naive loop of n additions:
//   Naive:  n  × InvModP  (~100 MulModP each)
//   Batch:  1  × InvModP  +  ~5n MulModP
//
// Algorithm:
//   1. Compute dx[i] = p2[i].x - p1[i].x for each general case.
//   2. Build prefix products: prefix[j] = dx[0]*dx[1]*...*dx[j].
//   3. Invert the final prefix product once.
//   4. Walk backwards, peeling off each individual inverse.
//   5. Complete all additions in one pass.
//====================================================================
static void AddPoints_Batch(EcPoint* results, EcPoint* points1, EcPoint* points2, int count)
{
    if (count <= 0) return;
    if (count == 1) {
        results[0] = AddPoints_Safe(points1[0], points2[0]);
        return;
    }

    // kind: 0=general, 1=p1 is identity, 2=p2 is identity,
    //       3=doubling (p1==p2), 4=inverse pair (p1==-p2)
    int*   kind   = new int[count];
    EcInt* dx_arr = new EcInt[count]; // dx for general entries; unused for others
    EcInt* dy_arr = new EcInt[count];

    // --- Pass 1: classify and store dx, dy ---
    int valid = 0;
    for (int i = 0; i < count; i++) {
        EcPoint& p1 = points1[i];
        EcPoint& p2 = points2[i];
        if (EcPoint_IsIdentity(p1)) { kind[i] = 1; continue; }
        if (EcPoint_IsIdentity(p2)) { kind[i] = 2; continue; }

        dx_arr[i] = p2.x; dx_arr[i].SubModP(p1.x);
        if (dx_arr[i].IsZero()) {
            dy_arr[i] = p2.y; dy_arr[i].SubModP(p1.y);
            kind[i] = dy_arr[i].IsZero() ? 3 : 4;
            continue;
        }
        dy_arr[i] = p2.y; dy_arr[i].SubModP(p1.y);
        kind[i] = 0;
        valid++;
    }

    // --- Collect indices of general entries ---
    int* vidx = new int[valid];
    { int v = 0; for (int i = 0; i < count; i++) if (kind[i] == 0) vidx[v++] = i; }

    // --- Batch inversion of dx values for general entries ---
    if (valid > 0) {
        EcInt* prefix = new EcInt[valid];
        prefix[0] = dx_arr[vidx[0]];
        for (int j = 1; j < valid; j++) {
            prefix[j] = prefix[j - 1];
            prefix[j].MulModP(dx_arr[vidx[j]]);
        }

        // One inversion of the full product
        EcInt inv = prefix[valid - 1];
        inv.InvModP();

        // Backward pass: recover each 1/dx[j]
        for (int j = valid - 1; j >= 1; j--) {
            // 1/dx[j] = inv * prefix[j-1]
            EcInt inv_dxj = inv;
            inv_dxj.MulModP(prefix[j - 1]);

            // Advance: inv = inv * dx[j]  →  inv becomes 1/prefix[j-1]
            inv.MulModP(dx_arr[vidx[j]]);

            // Store the recovered inverse back into dx_arr for pass 2
            dx_arr[vidx[j]] = inv_dxj;
        }
        dx_arr[vidx[0]] = inv; // last remaining = 1/dx[0]

        delete[] prefix;
    }

    // --- Pass 2: compute results ---
    for (int i = 0; i < count; i++) {
        EcPoint& p1 = points1[i];
        EcPoint& p2 = points2[i];
        switch (kind[i]) {
            case 1: results[i] = p2; break;
            case 2: results[i] = p1; break;
            case 3: results[i] = Ec::DoublePoint(p2); break;
            case 4: results[i] = EcPoint_Identity(); break;
            case 0: {
                // dx_arr[i] now holds 1/dx, dy_arr[i] holds dy
                EcInt lambda = dy_arr[i];
                lambda.MulModP(dx_arr[i]);      // λ = dy/dx
                EcInt lambda2 = lambda;
                lambda2.MulModP(lambda);         // λ²

                results[i].x = lambda2;
                results[i].x.SubModP(p1.x);
                results[i].x.SubModP(p2.x);     // x3 = λ² - x1 - x2

                results[i].y = p2.x;
                results[i].y.SubModP(results[i].x);
                results[i].y.MulModP(lambda);
                results[i].y.SubModP(p2.y);     // y3 = λ(x2-x3) - y2
                break;
            }
        }
    }

    delete[] kind;
    delete[] dx_arr;
    delete[] dy_arr;
    delete[] vidx;
}

#endif // __AVX2__
#endif // EC_AVX2_H
