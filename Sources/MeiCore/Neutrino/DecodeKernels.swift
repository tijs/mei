/// Metal 4 single-token kernels. Every pointer is bound to an immutable
/// address for the lifetime of a compiled decode graph.
enum NeutrinoDecodeKernels {
  static let source = """
  #define F device const float*
  #define O device float*
  #define U device const uint*
  #define H device const half*
  #define B device const uchar*
  #define ID uint i [[thread_position_in_grid]]
  #define GROUP uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]

  kernel void embedding(U step, B tier, U rows, B q4, H s4, B q3, H s3, B tail, H scale,
                        F special, device const char *lut, F nf4, F nf3, O out, ID) {
    uint token=step[0], k=tier[token], r=rows[token];
    if(k==3) { out[i]=special[r*2304+i]; return; }
    if(k==0) { out[i]=nf4[(q4[r*1152+i/2]>>(4*(i%2)))&15]*float(s4[r*18+i/128]); return; }
    if(k==1) {
      uint bit=i*3, j=r*864+bit/8, w=q3[j];
      if(bit%8>5) w|=uint(q3[j+1])<<8;
      out[i]=nf3[(w>>(bit%8))&7]*float(s3[r*18+i/128]); return;
    }
    B p=tail+r*504+(i/576)*126;
    uint end=(i%576/4+1)*7, j=(end-1)/8;
    uint w=(uint(p[(j+124)%126])<<16)|(uint(p[(j+125)%126])<<8)|p[j];
    ushort x=ushort(w>>(8*(j+1)-end));
    x=ushort(uint(x^(x>>8))*0x88b5u);
    x=ushort(uint(x^(x>>7))*0xdb2du);
    uint code=x^(x>>9), c=i%4;
    float a=lut[(code&1023)*4+((c+(code>>14))&3)];
    out[i]=(code&(1024u<<c)?-a:a)*(float(scale[r])/36);
  }

  // The first five butterfly stages stay within a SIMD group.
  inline float butterfly(float v, uint i) {
    #pragma unroll
    for (uint s = 1; s < 32; s *= 2) {
      float other = simd_shuffle_xor(v, ushort(s));
      v = (i & s) ? other - v : v + other;
    }
    return v;
  }

  template<uint n, uint m>
  inline void finishRotation(F sign, F q, O out, bool inv, uint t, threadgroup float *a) {
    constexpr uint width = n/m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Transpose the lane assignment so each remaining butterfly fits in
    // one SIMD group. The resulting column stays in registers for mixing.
    constexpr uint span = width / 32;
    for (uint j = t; j < width; j += 256) {
      uint column = j / span + (j % span) * 32;
      float v[m];
      for (uint k = 0; k < m; ++k) {
        float x = a[k * width + column];
        for (uint s = 1; s < span; s *= 2) {
          float other = simd_shuffle_xor(x, ushort(s));
          x = (j & s) ? other - x : x + other;
        }
        v[k] = x;
      }
      for (uint k = 0; k < m; ++k) {
        float sum = 0;
        for (uint l = 0; l < m; ++l) sum += v[l] * q[inv ? l*m+k : k*m+l];
        uint i = k * width + column;
        out[i] = sum * rsqrt(float(width)) * (inv ? sign[i] : 1);
      }
    }
  }

  template<uint n, uint m>
  inline void rotateVector(F src,F sign,F q,U cfg,O out,U step,B tier,uint g,uint t,threadgroup float *a) {
    bool inv=cfg[1]!=0;
    if(inv && tier[step[0]]==3) {
      for(uint i=t;i<n;i+=256) out[i]=src[i];
      return;
    }
    src+=g*n; out+=g*n;

    for (uint i = t; i < n; i += 256)
      a[i] = butterfly(src[i] * (inv ? 1 : sign[i]), i);
    finishRotation<n,m>(sign, q, out, inv, t, a);
  }

  kernel void transform(F src,F sign,F q,U cfg,O out,U step,B tier,GROUP) {
    threadgroup float a[3072];
    switch(cfg[0]) {
      case 1152: rotateVector<1152,9>(src,sign,q,cfg,out,step,tier,g,t,a); break;
      case 2304: rotateVector<2304,9>(src,sign,q,cfg,out,step,tier,g,t,a); break;
      case 3072: rotateVector<3072,3>(src,sign,q,cfg,out,step,tier,g,t,a); break;
    }
  }

  // Four SIMD groups per row. Each computes four of the original 16
  // partial sums, preserving the reduction order with fewer threads.
  kernel void longDense(device const uchar *matrix, device const float4 *x, U cfg,
                        device const float4 *other, O y, GROUP) {
    constexpr uint parts = 16, stride = parts * 32;
    threadgroup float partial[parts];
    uint width = cfg[0] / 4, lane = t % 32, group = t / 32;
    device const half4 *h = (device const half4*)matrix;
    device const float4 *f = (device const float4*)matrix;
    #pragma unroll
    for (uint part = group; part < parts; part += 4) {
      uint offset = part * 32 + lane, index = g * width + offset;
      float sum;
      if (width == 1152) {
        // Two 2304-element message inputs. The middle stripe straddles the split.
        constexpr uint split = 2304 / 4;
        sum = dot(float4(h[index]), x[offset]);
        uint middle = offset + stride;
        sum += dot(float4(h[index + stride]), middle < split ? x[middle] : other[middle - split]);
        if (offset + 2 * stride < 2 * split)
          sum += dot(float4(h[index + 2 * stride]), other[offset + 2 * stride - split]);
      } else {
        // Normal projections have 2304 or 3072 columns.
        sum = dot(cfg[1] ? float4(h[index]) : f[index], x[offset]);
        if (offset + stride < width)
          sum += dot(cfg[1] ? float4(h[index + stride]) : f[index + stride], x[offset + stride]);
      }
      sum = simd_sum(sum);
      if (!lane) partial[part] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!group) {
      float result = simd_sum(lane < parts ? partial[lane] : 0.f);
      if (!lane) y[g] = result;
    }
  }

  // Pack two 64-column or four 32-column rows into one SIMD group.
  kernel void dense(device const uchar *matrix,F x,U cfg,O y,ID) {
    uint n = cfg[0];
    uint lanes = min(32u, n / 4);
    uint row = i / lanes, lane = i % lanes;
    uint start = row * n;
    float sum = 0;
    for (uint col = lane * 4; col < n; col += 128) {
      uint j = start + col;
      float4 v = cfg[1] ? float4(*((device const half4*)(matrix+j*2))) : *((device const float4*)(matrix+j*4));
      sum += dot(v,*((device const float4*)(x+col)));
    }
    if (lanes == 32) sum = simd_sum(sum);
    else {
      for (uint stride = lanes / 2; stride; stride /= 2)
        sum += simd_shuffle_xor(sum, ushort(stride));
    }
    if (!lane) y[row] = sum;
  }
  // Four independent rows per SIMD group. Preserve the dense projection's
  // reduction order and add the correction before writing each output row.
  kernel void correctRows(device const half4 *matrix, device const float4 *low,
                          F base, O output, ID) {
    uint row = i / 8, lane = i % 8;
    float sum = dot(float4(matrix[i]), low[lane]);
    for (uint stride = 4; stride; stride /= 2)
      sum += simd_shuffle_xor(sum, ushort(stride));
    if (!lane) output[row] = base[row] + sum;
  }

  // Both message gates read the same 64 inputs. Two sets of 16 lanes
  // reduce adjacent rows independently, then apply both gates in place
  // of writing two intermediate projection vectors.
  kernel void controlRows(F raw, F message, F low, H forget, H gate, O out, ID) {
    uint row = i / 16, lane = i % 16;
    float4 v = ((device const float4*)low)[lane];
    float f = dot(float4(((device const half4*)forget)[i]), v);
    float h = dot(float4(((device const half4*)gate)[i]), v);
    for (ushort stride = 8; stride; stride /= 2) {
      f += simd_shuffle_xor(f, stride);
      h += simd_shuffle_xor(h, stride);
    }
    if (!lane) out[row] = raw[row] - raw[row] * tanh(f) + message[row] * tanh(h);
  }
  // One threadgroup per route. Feed the activation directly to the
  // butterfly without materializing a separate 8 x 1152 vector.
  kernel void actRotate(F pair, F sign, F q, O out, GROUP) {
    threadgroup float a[1152];
    pair += g * 2304;
    for (uint i = t; i < 1152; i += 256) {
      float x = pair[i], y = pair[i + 1152];
      float v = 4*tanh(x/4)/(1+exp(-x))*(25*tanh(y/25));
      a[i] = butterfly(v * sign[i], i);
    }
    finishRotation<1152,9>(sign, q, out + g * 1152, false, t, a);
  }

  inline float reduce256(float x,threadgroup float *s,uint t) {
    float a=simd_sum(x);
    if(!(t%32)) s[t/32]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v=simd_sum(t%32<8?s[t%32]:0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
  }
  // Attention needs both vectors. The dense correction reads normalized
  // values and the grouped projections read the rotated values.
  kernel void normRotate(F src, F weight, F sign, F q, O normalized, O out, GROUP) {
    threadgroup float a[2304], buf[8];
    float sum = 0;
    for (uint i = t; i < 2304; i += 256) sum += src[i] * src[i];
    float scale = rsqrt(reduce256(sum, buf, t) / 2304 + 1e-6f);
    for (uint i = t; i < 2304; i += 256) {
      float v = src[i] * scale * weight[i];
      normalized[i] = v;
      a[i] = butterfly(v * sign[i], i);
    }
    finishRotation<2304,9>(sign, q, out, false, t, a);
  }

  kernel void normalizeRows(F x,F weight,O y,GROUP) {
    threadgroup float s[8]; float a=0;
    for(uint i=t;i<2304;i+=256) a+=x[i]*x[i];
    float scale=rsqrt(reduce256(a,s,t)/2304+1e-6f);
    for(uint i=t;i<2304;i+=256) y[i]=x[i]*scale*weight[i];
  }
  template<uint count, bool normalize = false>
  inline void depthMix(F a,F b,F c,F d,F e,F q,O y,uint t,threadgroup float2 *sums,
                       threadgroup float4 *mixed = nullptr) {
    F rows[5] = {a,b,c,d,e};
    // Two SIMD groups compute the squared norm and query dot per state.
    if (t < count * 64) {
      uint state = t / 64;
      float2 pair = 0;
      for (uint i = t % 64; i < 576; i += 64) {
        float4 x = ((device const float4*)rows[state])[i];
        float4 w = ((device const float4*)q)[i];
        pair += float2(dot(x,x), dot(x,w));
      }
      pair = simd_sum(pair);
      if (t % 32 == 0) sums[t / 32] = pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm[count], score[count], peak = -INFINITY, total = 0;
    #pragma unroll
    for (uint j = 0; j < count; ++j) {
      float2 stats = sums[2*j] + sums[2*j+1];
      norm[j] = rsqrt(stats.x / 2304 + 1e-6f);
      score[j] = stats.y * norm[j] / 48;
      peak = max(peak,score[j]);
    }
    #pragma unroll
    for (uint j = 0; j < count; ++j) {
      score[j] = exp(score[j] - peak);
      total += score[j];
    }
    for (uint i = t; i < 576; i += (normalize ? 256 : count * 64)) {
      float4 v = 0;
      #pragma unroll
      for (uint j = 0; j < count; ++j)
        v += ((device const float4*)rows[j])[i] * norm[j] * (score[j] / total);
      ((device float4*)y)[i] = v;
      if (normalize) mixed[i] = v;
    }
  }
  kernel void mixRows(F a,F b,F c,F d,F e,F q,U cfg,O y,GROUP) {
    threadgroup float2 sums[10];
    switch(cfg[0]) {
      case 1: depthMix<1>(a,b,c,d,e,q,y,t,sums); break;
      case 2: depthMix<2>(a,b,c,d,e,q,y,t,sums); break;
      case 3: depthMix<3>(a,b,c,d,e,q,y,t,sums); break;
      case 4: depthMix<4>(a,b,c,d,e,q,y,t,sums); break;
      case 5: depthMix<5>(a,b,c,d,e,q,y,t,sums); break;
    }
  }

  // Preserve the reduction order of normalizeRows while avoiding a second dispatch.
  kernel void mixNorm(F a,F b,F c,F d,F e,F q,U cfg,O y,O normalized,GROUP) {
    threadgroup float2 sums[8];
    threadgroup float4 mixed[576];
    threadgroup float buf[8];
    switch (cfg[0]) {
      case 1: depthMix<1,true>(a,b,c,d,e,q,y,t,sums,mixed); break;
      case 2: depthMix<2,true>(a,b,c,d,e,q,y,t,sums,mixed); break;
      case 3: depthMix<3,true>(a,b,c,d,e,q,y,t,sums,mixed); break;
      case 4: depthMix<4,true>(a,b,c,d,e,q,y,t,sums,mixed); break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *x = (threadgroup float*)mixed;
    float sum = 0;
    for (uint i = t; i < 2304; i += 256) sum += x[i] * x[i];
    float scale = rsqrt(reduce256(sum, buf, t) / 2304 + 1e-6f);
    for (uint i = t; i < 2304; i += 256) normalized[i] = x[i] * scale;
  }

  // Four physical slots leave the current write disjoint from all three
  // committed history rows. A failed token can be retried at the same offset.
  kernel void convolution(F x,F taps,F dyn,U cfg,U step,O history,O out,ID) {
    uint n=cfg[0],pos=step[1];
    float y=x[i];
    for(uint j=0;j<=min(pos,3u);j++) {
      float v=j?history[((pos-j)%4)*n+i]:x[i];
      if(cfg[1]) { y+=v*taps[j*n+i]; y+=v*dyn[(i/128)*4+j]; }
      else y+=v*taps[i*4+3-j];
    }
    history[pos%4*n+i]=x[i];
    out[i]=y*rsqrt(cfg[1]?9.f:5.f);
  }
  kernel void clipRows(F x,F weights,U cfg,O out,GROUP) {
    uint n=cfg[0]; float total=0;
    for(uint i=t;i<n;i+=32) { float v=x[g*n+i]*weights[g*n+i]; total+=v*v; }
    float limit=n==16?8.f:22.627417f;
    float scale=limit/max(limit,sqrt(simd_sum(total)));
    for(uint i=t;i<n;i+=32) out[g*n+i]=x[g*n+i]*weights[g*n+i]*scale;
  }
  // Head-major ring with adjacent 128-element FP16 key and value vectors.
  kernel void appendKV(F k,F v,U step,U capacity,device half *kv,GROUP) {
    uint i=g*128+t*4, base=(g*capacity[0]+step[1]%capacity[0])*256+t*4;
    float4 a=((device const float4*)k)[i/4], b=((device const float4*)v)[i/4];
    float ka=22.627417f/max(22.627417f,sqrt(simd_sum(dot(a,a))));
    float vb=rsqrt(simd_sum(dot(b,b))/128+1e-6f);
    ((device half4*)kv)[base/4]=half4(a*ka);
    ((device half4*)kv)[base/4+32]=half4(b*vb);
  }
  // Online softmax starts with the attention sink as a zero-valued entry.
  kernel void attention(F query,F rel,F matrix,F sink,H kv,U step,U capacity,O out,GROUP) {
    // Each KV head serves three query heads. The eight blocks per KV
    // head partition history by age, with eight SIMD groups per block.
    uint block = g % 8, kvHead = g / 8;
    uint pos = step[1], n = min(pos + 1, capacity[0] == 1025 ? 1024u : 8192u);
    uint part = t / 32;
    t %= 32;
    float4 q[3], y[3];
    float peak[3], total[3], relative[3];
    #pragma unroll
    for (uint h = 0; h < 3; ++h) {
      uint head = 3 * kvHead + h;
      q[h] = float4(half4(((device const float4*)query)[head * 32 + t]));
      peak[h] = float(half(sink[head]));
      // Only partition zero includes the sink's probability mass.
      total[h] = (part == 0 && block == 0) ? 1.f : 0.f;
      y[h] = 0;
      relative[h] = t < 16 ? rel[head * 16 + t] : 0;
    }
    for (uint j = part + block * 8; j < n; j += 64) {
      uint slot = capacity[0] == 1025 ? (pos - j) % 1025u : pos - j;
      uint base = (kvHead * capacity[0] + slot) * 256;
      device const half4 *p = (device const half4*)(kv + base);
      float4 key = float4(p[t]), value = float4(p[32 + t]);
      float r = (j < 1024 && t < 16) ? matrix[j * 16 + t] : 0;
      #pragma unroll
      for (uint h = 0; h < 3; ++h) {
        float bias = relative[h] * r;
        float score = simd_sum(dot(q[h], key)) * rsqrt(128.f) + float(half(simd_sum(bias)));
        float m = max(peak[h], score), u = exp(peak[h] - m), w = exp(score - m);
        total[h] = total[h] * u + w;
        // Round the rescaled history before adding the new weighted value.
        y[h] = fma(value, float4(w), y[h] * u);
        peak[h] = m;
      }
    }
    threadgroup float4 partial[3][8][32];
    threadgroup float2 stats[3][8];
    #pragma unroll
    for (uint h = 0; h < 3; ++h) {
      partial[h][part][t] = y[h];
      if (!t) stats[h][part] = float2(peak[h], total[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One SIMD group per query head combines the eight local partitions.
    if (part >= 3) return;
    float maximum = simd_max(t < 8 ? stats[part][t].x : -INFINITY);
    float denom = 0;
    float4 result = 0;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
      float rescale = exp(stats[part][j].x - maximum);
      denom += stats[part][j].y * rescale;
      result += partial[part][j][t] * rescale;
    }
    uint offset = ((3 * kvHead + part) * 8 + block) * 132;
    ((device float4*)out)[offset / 4 + t] = result;
    if (!t) { out[offset + 128] = maximum; out[offset + 129] = denom; }
  }
  // Rescale block sums to one maximum before applying the output gate.
  kernel void mergeAttention(F src,F gate,O out,GROUP) {
    uint i=g*128+t*4;
    src+=g*8*132;
    float maximum=simd_max(t<8?src[t*132+128]:-INFINITY);
    float4 y=0;
    float total=0;
    #pragma unroll
    for(uint j=0;j<8;++j) {
      float rescale=exp(src[j*132+128]-maximum);
      total+=src[j*132+129]*rescale;
      y+=((device const float4*)src)[j*33+t]*rescale;
    }
    ((device float4*)out)[i/4]=float4(half4(y/total))/(1+exp(-((device const float4*)gate)[i/4]));
  }

  kernel void selectRoutes(F logits,F bias,U gu,U dn,device uint *a,device uint *b,O weights,GROUP) {
    // One SIMD group owns all 128 experts. Each lane keeps four
    // candidates in registers, preferring the lower ID on equal scores.
    uint4 indices = t + uint4(0, 32, 64, 96);
    float4 raw, scores, ranked;
    for (uint i = 0; i < 4; ++i) {
      raw[i] = logits[indices[i]];
      scores[i] = 1 / (1 + exp(-raw[i]));
      ranked[i] = scores[i] + bias[indices[i]];
    }
    // Invalid ranks must not yield duplicate descriptor writes. Keep the
    // indices valid and propagate failure through the route weights.
    bool invalid = simd_any(any((as_type<uint4>(raw) & 0x7f800000u) == 0x7f800000u)
                         || any((as_type<uint4>(ranked) & 0x7f800000u) == 0x7f800000u));
    if (invalid) ranked = 0;
    uint id = 128;
    float sum = 0, score = 0;
    for (uint slot = 0; slot < 8; ++slot) {
      uint local = 0;
      for (uint k = 1; k < 4; ++k)
        if (ranked[k] > ranked[local]) local = k;
      float peak = simd_max(ranked[local]);
      uint best = simd_min(ranked[local] == peak ? indices[local] : 128u);
      float value = simd_shuffle(scores[local], ushort(best % 32));
      sum += value;
      if (t == slot) { id = best; score = value; }
      ranked = select(ranked, float4(-INFINITY), indices == best);
    }
    // Normalize in selection order but scatter in increasing expert ID
    // order, preserving the reference path's accumulation order.
    uint rank = 0;
    for (uint i = 0; i < 8; ++i) rank += uint(simd_broadcast(id, ushort(i)) < id);
    if(t==0) {
      a[0]=b[0]=0; a[1]=2304; b[1]=1152; a[2]=b[2]=1;
      a[3]=b[3]=18432; a[4]=b[4]=1;
    }
    if(t<8) {
      uint best=id, j=5+rank*3;
      a[j]=gu[best*2]; b[j]=dn[best*2];
      a[j+1]=gu[best*2+1]; b[j+1]=dn[best*2+1];
      a[j+2]=b[j+2]=best;
      weights[rank] = invalid || sum == 0 ? NAN : 8 * score / sum;
    }
  }
  // The ring stores the raw projection, before convolution and residual.
  inline float addConvolution(float x, F taps, float residual, uint pos, O history, uint i) {
    float y = x;
    for (uint j = 0; j <= min(pos, 3u); ++j) {
      float v = j ? history[((pos - j) % 4) * 2304 + i] : x;
      y += v * taps[i * 4 + 3 - j];
    }
    history[pos % 4 * 2304 + i] = x;
    // Keep the rounding boundary of the original separate dispatches.
    {
      #pragma clang fp contract(off)
      return residual + y * rsqrt(5.f);
    }
  }
  kernel void postAttention(F x, F taps, F residual, U step, O history, O out, ID) {
    out[i] = addConvolution(x[i], taps, residual[i], step[1], history, i);
  }
  kernel void postMLP(F rows, F weights, F taps, F residual, U step, O history, O out, ID) {
    float sum = 0;
    for (uint j = 0; j < 8; ++j) sum += rows[j * 2304 + i] * weights[j];
    out[i] = addConvolution(sum, taps, residual[i], step[1], history, i);
  }
  kernel void finishRows(F a,F b,F c,F d,U perm,O out,ID) {
    uint j=perm[i];
    float v=j<32768?a[j]:j<98304?b[j-32768]:j<200000?c[j-98304]:d[j-200000];
    // Test the exponent bits before softcapping, even under fast math.
    out[i]=(as_type<uint>(v)&0x7f800000u)==0x7f800000u?v:30*tanh(v/30);
  }

  // Preserve the original offsets and bit rate. Group each word across
  // 32 rows so a SIMD group reads consecutive halfwords, including the seed.
  kernel void stripeTiles(device ushort *out, device const ushort *payload,
                          device const uint *descriptors, constant uint &tilesPerExpert,
                          uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, plane = (index / 32) % 9;
    uint tile = index / 288, expert = tile / tilesPerExpert;
    uint rate = descriptors[2 * expert];
    uint offset = descriptors[2 * expert + 1] / 2
                + ((tile % tilesPerExpert) * 9 + plane) * 32 * rate;
    for (uint w = 0; w < rate; ++w)
      out[offset + w * 32 + lane] = planeWord(payload + offset, lane, rate, w);
  }

  // Each 32 x 576 tile has 16 steps. Interleave all nine planes at each
  // step so the whole threadgroup reads 288 consecutive char4 vectors.
  kernel void expandTiles(device char4 *out, device const ushort *payload,
                          device const uint *descriptors, device const char *lut,
                          constant uint &tilesPerExpert, uint index [[thread_position_in_grid]]) {
    uint lane = index % 32, plane = (index / 32) % 9;
    uint tile = index / 288, expert = tile / tilesPerExpert;
    uint rate = descriptors[2 * expert];
    device const ushort *base = payload + descriptors[2 * expert + 1] / 2
                               + (tile % tilesPerExpert) * 288 * rate;
    vec<ushort, 16> codes;
    switch (rate) {
      case 4: codes = planeCodes<4>(base, lane, plane); break;
      case 5: codes = planeCodes<5>(base, lane, plane); break;
      case 6: codes = planeCodes<6>(base, lane, plane); break;
      case 7: codes = planeCodes<7>(base, lane, plane); break;
      default: codes = planeCodes<8>(base, lane, plane); break;
    }
    out += tile * 4608 + plane * 32 + lane;
    for (uint j = 0; j < 16; ++j) {
      ushort code = codes[j];
      uint offset = (code & 1023) * 8 + (code >> 14);
      char4 w = *((device const packed_char4*)(lut + offset));
      out[j * 288] = select(w, -w, (code & ushort4(1024, 2048, 4096, 8192)) != 0);
    }
  }

  kernel void expandedBlock(device const char4 *weights, device const half *scales,
                            constant uint *params, device const float4 *input,
                            device float *output, uint2 pos [[thread_position_in_grid]]) {
    uint lane = pos.x % 32, plane = pos.y, columns = params[1];
    uint row = pos.x;
    if (params[4]) {
      uint slot = pos.x / 2304;
      row = params[7 + slot * 3] * 2304 + pos.x % 2304;
      if (columns == 1152) input += slot * (1152 / 4);
    }
    weights += (row / 32) * (columns / 576) * 4608 + plane * 32 + lane;
    threadgroup float partial[9][32];
    float sum = 0;
    for (uint tile = 0; tile < columns / 576; ++tile) {
      #pragma unroll
      for (uint j = 0; j < 16; ++j) {
        sum += dot(float4(weights[tile * 4608 + j * 288]), input[tile * 144 + plane * 16 + j]);
      }
    }
    partial[plane][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (plane == 0) {
      for (uint i = 1; i < 9; ++i) sum += partial[i][lane];
      output[pos.x] = sum * (float(scales[row]) / 36.0f);
    }
  }

  // The five-bit K/V matrices use groups of 64. Store centroid pairs
  // in row order, leaving scale multiplication in float at decode time.
  kernel void expandNF5(device half2 *out, device const uchar *src,
                        device const half2 *levels, constant uint &groups,
                        uint index [[thread_position_in_grid]]) {
    uint row = index / (32 * groups), tid = index % 32, group = index / 32 % groups;
    uint lane = row % 32;
    src += ((row / 32) * groups + group) * 1280;
    uint low = src[(tid / 16) * 512 + lane * 16 + tid % 16];
    uint high = src[1024 + lane * 8 + tid / 4] >> ((tid % 4) * 2);
    out[index] = levels[low | ((high & 3) << 8)];
  }

  kernel void expandedNF5(device const half2 *values, device const half *scales,
                          constant uint &groups, device const float2 *input,
                          device float *output, uint index [[thread_position_in_grid]],
                          uint tid [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    float2 accum = 0;
    for (uint group = 0; group < groups; ++group) {
      float2 v = float2(values[(row * groups + group) * 32 + tid]);
      float scale = float(scales[(row / 32 * groups + group) * 32 + row % 32]);
      accum = fma(input[group * 32 + tid], v * scale, accum);
    }
    float sum = simd_sum(accum.x + accum.y);
    if (tid == 0) output[row] = sum;
  }

  // Each lane reads one word containing two consecutive groups for that lane.
  kernel void pairNF4(device ushort2 *out, device const ushort *src, U groups, H scales, ID) {
    uint count = groups[0] / 2;
    uint row = i / (32 * count), lane = i % 32, pair = i / 32 % count;
    uint base = (row / 32 * count + pair) * 2048 + row % 32 * 8 + lane / 8 * 256 + lane % 8;
    if (pair == 0 && lane < groups[0]) {
      device half *rows = (device half*)(out + groups[1]);
      rows[row * groups[0] + lane] = scales[(row / 32 * groups[0] + lane) * 32 + row % 32];
    }
    out[i] = ushort2(src[base], src[base + 1024]);
  }

  kernel void pairedNF4(device const ushort2 *src, H scales, device const half2 *levels,
                        device const float4 *input, O output, U groups, ID) {
    uint row = i / 32, lane = i % 32, count = groups[0] / 2;
    half own = lane < groups[0] ? scales[row * groups[0] + lane] : 0;
    float4 accum = 0;
    for (uint pair = 0; pair < count; ++pair) {
      ushort2 codes = src[(row * count + pair) * 32 + lane];
      #pragma unroll
      for (uint j = 0; j < 2; ++j) {
        uint group = pair * 2 + j, w = codes[j];
        float4 v = float4(float2(levels[w & 255]), float2(levels[w >> 8]));
        float scale = float(simd_broadcast(own, ushort(group)));
        accum = fma(input[group * 32 + lane], v * scale, accum);
      }
    }
    float sum = simd_sum(dot(accum, float4(1)));
    if (!lane) output[row] = sum;
  }
  """
}
