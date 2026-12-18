import Foundation
import MLX

/// All offsets refer to the checksum-pinned Majorana 1 bundle.
struct MajoranaWeights {
  let data: Data
  let directory: Directory
  let lut: MLXArray

  init(_ data: Data) throws {
    self.data = data
    directory = try Directory(data)
    lut = try Self.read("output.trellis_lut", directory, data)
  }

  func read(_ key: String) throws -> MLXArray { try Self.read(key, directory, data) }

  private static func read(_ key: String, _ d: Directory, _ data: Data) throws -> MLXArray {
    guard let t = d.tensors[key] else { throw Invalid("Missing " + key) }
    let bytes = data[(d.base + t.bytes.lowerBound)..<(d.base + t.bytes.upperBound)]
    let a: MLXArray
    switch t.type {
    case 0: a = MLXArray(bytes, type: Float.self)
    case 1: a = MLXArray(bytes, type: Float16.self)
    case 24: a = MLXArray(bytes, type: UInt8.self)
    case 25: a = MLXArray(bytes, type: UInt16.self)
    case 26: a = MLXArray(bytes, type: UInt32.self)
    case 30: a = MLXArray(bytes, type: UInt16.self).view(dtype: .bfloat16).asType(.float32)
    default: throw Invalid("Unsupported " + key)
    }
    return a.reshaped(Array(t.shape.reversed()))
  }
}

/// One row per SIMD group. A routed slot indexes its own expert on device.
/// The gate and up halves have independent descriptors and sign vectors.
struct MajoranaProjection {
  private let pre, post, matrix: [MLXArray]
  private let n, m, parts, used, inputBlock, outputBlock: Int
  private let empty = MLXArray([UInt32(0), 0])

  init(_ weights: MajoranaWeights, _ name: String, bank: Int? = nil) throws {
    let suffix = bank.map { "_\($0)" } ?? ""
    func component(_ key: String) -> String { name + ".trellis_" + key + suffix }
    func read(_ key: String) throws -> MLXArray { try weights.read(component(key)) }
    let kind = name.split(separator: ".").last!
    let (width, height, ri, ro): (Int, Int, Int, Int)
    switch kind {
    case "attn_q", "attn_gate": (width, height, ri, ro) = (2304, 3072, 768, 3072)
    case "attn_output": (width, height, ri, ro) = (3072, 2304, 3072, 768)
    case "attn_k", "attn_v": (width, height, ri, ro) = (2304, 1024, 768, 1024)
    case "attn_rel": (width, height, ri, ro) = (2304, 384, 768, 384)
    case "attn_k_conv_proj", "attn_v_conv_proj": (width, height, ri, ro) = (2304, 32, 768, 32)
    case "ffn_gate_up_exps": (width, height, ri, ro) = (2304, 1152, 768, 384)
    case "ffn_down_exps": (width, height, ri, ro) = (1152, 2304, 384, 768)
    case "output":
      guard let bank, (0..<3).contains(bank) else { throw Invalid("Invalid head bank") }
      (width, height, ri, ro) = (2304, [138224, 32544, 29232][bank], 256, 1)
    default: throw Invalid("Unknown projection " + name)
    }
    n = width
    m = height
    inputBlock = ri
    outputBlock = ro
    parts = kind == "ffn_gate_up_exps" ? 2 : 1
    used = kind.hasSuffix("_exps") ? 8 : 1
    let desc = try read("desc")
    let signs = try read("signs")
    let scales = try read("scale")
    let scale = scales.size == 1 ? concatenated([scales, scales]) : scales
    let io = try weights.directory.tensors[component("io_scale")].map { _ in try read("io_scale") }
    let dummy = MLXArray([Float(0), 0])
    let rbs = try bank.map { _ in try read("rbs") }
    let common = [n, m, parts, used, io == nil ? 0 : 1, rbs == nil ? 0 : 1]
    func parameters(_ block: Int, _ output: Int) -> MLXArray {
      MLXArray((common + [block, output]).map(UInt32.init))
    }
    pre = [desc, signs, scale, io ?? dummy, parameters(ri, 0)]
    post = [desc, signs, scale, io ?? dummy, parameters(ro, 1)]
    matrix = try [desc, read("codes"), read("gamma"), weights.lut, rbs ?? dummy, parameters(ri, 0)]
  }

  /// One descriptor per group of up to eight slots for the same expert.
  /// The 128 experts contribute at most one partial group each. Full groups
  /// number at most one per token because each token selects eight experts.
  /// Keep the count on device and mark unused descriptors with a zero header.
  static func expertRuns(_ ids: MLXArray) -> MLXArray? {
    guard ids.ndim == 2, ids.dim(1) == 8, (32...128).contains(ids.dim(0)) else { return nil }
    return pack(
      [ids, MLXArray([UInt32(ids.size)])], grid: (128, 1, 1), threadGroup: (128, 1, 1),
      outputShapes: [[ids.dim(0) + 128, 9]], outputDTypes: [.uint32])[0]
  }

  func callAsFunction(_ x: MLXArray, _ ids: MLXArray? = nil, runs: MLXArray? = nil) -> MLXArray {
    let count = x.dim(0) * used * parts
    let selection = ids ?? empty
    func rotate(_ input: MLXArray, _ args: [MLXArray], _ width: Int, _ block: Int) -> MLXArray {
      let size = block == 1 ? 128 : min(block, 256)
      let groups = block == 1 ? (width + 127) / 128 : width / block
      return Self.rotation(
        args + [selection, input], grid: (groups * size, count, 1),
        threadGroup: (size, 1, 1), outputShapes: [[count, width]], outputDTypes: [.float32])[0]
    }
    let xr = rotate(x.asType(.float32), pre, n, inputBlock)
    // Group equal expert IDs only during prefill. Each SIMD group decodes
    // weights once for up to eight inputs and writes the original slot order.
    let grouped = x.dim(0) >= 8
    let kernel: MLXFast.MLXFastKernel
    let rows: Int
    let order: MLXArray
    if let runs, used == 8 {
      kernel = Self.routed
      rows = runs.dim(0) * parts
      order = runs
    } else if grouped && used == 1 && count % 8 == 0 {
      kernel = Self.dense
      rows = count / 8
      order = empty
    } else {
      kernel = grouped ? Self.prefill : Self.product
      rows = count
      order = grouped && used > 1 ? argSort(selection.flattened()).asType(.uint32) : empty
    }
    let z = kernel(
      matrix + [selection, xr, order], grid: (m * 32, rows, 1),
      threadGroup: (128, 1, 1), outputShapes: [[count, m]], outputDTypes: [.float32])[0]
    return rotate(z, post, m, outputBlock).reshaped(used == 1 ? [-1, m] : [-1, used, parts * m])
  }

  private static let pack = MLXFast.metalKernel(
    name: "mei_majorana_pack",
    inputNames: ["ids", "sizeIn"], outputNames: ["runs"],
    source: """
      // Each thread owns one expert. Prefix sums give it disjoint output
      // rows. Store the original slot indices to preserve the reduction order.
      uint e=thread_position_in_grid.x, size=sizeIn[0];
      threadgroup uint counts[128];
      uint hits=0;
      for(uint k=0;k<size;k++) hits+=uint(ids[k]==e);
      counts[e]=(hits+7)/8;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint start=0;
      for(uint j=0;j<e;j++) start+=counts[j];
      if(e==127) {
        for(uint i=start+counts[e];i<size/8+128;i++) runs[i*9]=0;
      }
      uint offset=0;
      if(hits) {
        for(uint k=0;k<size;k++) {
          if(ids[k]!=e) continue;
          uint base=(start+offset/8)*9;
          if(offset%8==0) runs[base]=(e<<8)|min(8u,hits-offset);
          runs[base+1+offset%8]=k;
          offset++;
        }
      }
      """)

  private static let rotation = MLXFast.metalKernel(
    name: "mei_majorana_rotation",
    inputNames: ["desc", "signs", "scales", "io", "cfg", "ids", "x"], outputNames: ["result"],
    source: """
      uint n=cfg[0], m=cfg[1], parts=cfg[2], used=cfg[3], block=cfg[6], post=cfg[7];
      uint slot=threadgroup_position_in_grid.y, p=slot%parts;
      uint im=(used==1 ? 0 : ids[slot/parts])*parts+p;
      uint width=post ? m : n;
      uint tid=thread_position_in_threadgroup.x, stride=threads_per_threadgroup.x;
      uint base=threadgroup_position_in_grid.x*(block==1 ? stride : block);
      uint src=post ? slot : (parts==2 ? slot/(parts*used) : slot);
      bool raw=desc[8*im]==2;
      uint sb=im*((m+n)/8)+(post ? n/8 : 0);
      uint ib=(im/parts)*(n+parts*m)+(post ? n+p*m : 0);
      threadgroup float tile[3072];
      if(block==1 || raw) {
        for(uint j=tid;j<(block==1 ? stride : block);j+=stride) {
          uint i=base+j;
          if(i>=width) continue;
          float v=x[src*width+i];
          if(!raw && !(signs[sb+i/8] & (128u>>(i%8)))) v=-v;
          if(post) v*=scales[im];
          if(cfg[4]) v*=io[ib+i];
          result[slot*width+i]=v;
        }
        return;
      }
      for(uint j=tid;j<block;j+=stride) {
        uint i=base+j;
        float v=x[src*width+i];
        if(!post && cfg[4]) v*=io[ib+i];
        if(!post && !(signs[sb+i/8] & (128u>>(i%8)))) v=-v;
        tile[j]=v;
      }
      uint radix=block%12==0 ? 12 : 1, len=block/radix;
      for(uint h=1;h<len;h*=2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=tid;j<block/2;j+=stride) {
          uint a=j+(j/h)*h;
          float u=tile[a], v=tile[a+h];
          tile[a]=u+v;
          tile[a+h]=u-v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint H[12]={0xffd,0x554,0xc37,0x691,0x0df,0xa45,0x373,0x919,0xdc3,0x469,0x70f,0x1a5};
      for(uint j=tid;j<block;j+=stride) {
        uint i=base+j;
        float v=tile[j];
        if(radix==12) {
          v=0;
          uint mask=H[j/len];
          for(uint k=0;k<12;k++) {
            float t=tile[k*len+j%len];
            v+=((mask>>k)&1) ? t : -t;
          }
        }
        v*=rsqrt(float(block));
        if(post) {
          if(!(signs[sb+i/8] & (128u>>(i%8)))) v=-v;
          v*=scales[im];
          if(cfg[4]) v*=io[ib+i];
        }
        result[slot*width+i]=v;
      }
      """)

  private static let product = makeProduct(false)
  private static let prefill = makeProduct(true)

  private static let routed = makeProduct(true, routed: true)
  private static let dense = makeProduct(true, dense: true)

  private static func makeProduct(
    _ grouped: Bool, dense: Bool = false, routed: Bool = false
  ) -> MLXFast.MLXFastKernel {
    MLXFast.metalKernel(
      name: routed ? "mei_majorana_routed" : dense ? "mei_majorana_dense"
        : grouped ? "mei_majorana_prefill" : "mei_majorana_product",
      inputNames: ["desc", "codes", "gains", "lut", "rbs", "cfg", "ids", "x", "order"],
      outputNames: ["result"],
      source: """
        constexpr uint batch=\(grouped ? 8 : 1);
        uint n=cfg[0], m=cfg[1], parts=cfg[2], used=cfg[3];
        uint slot=thread_position_in_grid.y, r=thread_position_in_grid.x/32;
        uint lane=thread_position_in_grid.x%32;
        constexpr bool dense=\(dense ? "true" : "false");
        uint first=slot/parts, part=slot%parts;
        uint slots[batch];
        uint im=0, length=batch;
        constexpr bool routed=\(routed ? "true" : "false");
        if(routed) {
          uint meta=order[first*9];
          length=meta&255;
          if(length==0) return;
          im=(meta>>8)*parts+part;
          for(uint j=0;j<length;j++) slots[j]=order[first*9+1+j]*parts+part;
        } else if(dense) {
          for(uint j=0;j<batch;j++) slots[j]=slot*batch+j;
        } else {
          slots[0]=(batch==1 || used==1) ? slot : order[first]*parts+part;
          uint expert=used==1 ? 0 : ids[slots[0]/parts];
          im=expert*parts+part;
          length=1;
          if(batch>1) {
            if(first%batch!=0 && (used==1 || ids[order[first-1]]==expert)) return;
            for(uint k=1;k<batch && (first+k)%batch!=0 && (first+k)*parts<threads_per_grid.y;k++) {
              uint next=used==1 ? first+k : order[first+k];
              if(used!=1 && ids[next]!=expert) break;
              slots[length++]=next*parts+part;
            }
          }
        }
        uint d=8*im, kind=desc[d], bits=desc[d+1], offset=desc[d+2];
        uint nb=n/16, mb=m/16, a=r/16;
        float sums[batch]={};
        if(kind==2) {
          const float fp[8]={0,0.5f,1,1.5f,2,3,4,6};
          for(uint c=lane;c<n;c+=32) {
            uint i=r*n+c;
            uint nib=(codes[offset+i/4]>>(4*(i%4)))&15;
            uint b=(codes[offset+m*n/4+i/32]>>(8*((i/16)%2)))&255;
            uint e=(b>>3)&15, f=b&7;
            float s=e ? as_type<float>(((e+120)<<23)|(f<<20)) : float(f)/512;
            float w=fp[nib&7]*s;
            if((nib>>3)^(b>>7)) w=-w;
            for(uint j=0;j<length;j++) sums[j]+=w*x[slots[j]*n+c];
          }
        } else {
          uint v=kind==3 ? 4 : 1, words=16*bits/v;
          // All supported widths are multiples of 128. Four adjacent
          // weights share a tile, scale and at most three packed words.
          for(uint c=lane*4;c<n;c+=128) {
            uint b=c/16, diagonal=a+b;
            uint gi=desc[d+6]==1 ? b : mb+nb-1-diagonal-uint(diagonal>=nb);
            float gain=float(gains[im*(mb+nb)+gi]);
            if(cfg[5]) gain*=rbs[r*9+c/256];
            uint start=offset+(a*nb+b)*words;
            uint pos=((r%16)*16+c%16)/v*bits, w=pos/16;
            // Each tile has at least four words. The next two reads can
            // cross the tile boundary only once. Avoid integer division in
            // the single-row loop while preserving the original bit stream.
            uint w1=batch==1 ? (w+1 < words ? w+1 : 0) : (w+1)%words;
            uint pair=(uint(codes[start+w])<<16)|uint(codes[start+w1]);
            uint a0=desc[d+4], a1=desc[d+5], table=desc[d+3];
            float4 weights;
            if(kind==3) {
              uint state=(pair>>(16-pos%16))&65535u;
              uint hash=((state*a0)>>16)|((state*a1)&0xffff0000u);
              for(uint k=0;k<4;k++) weights[k]=float(lut[table+((hash>>(8*k))&255)]);
            } else {
              uint shift=pos%16;
              uint w2=batch==1 ? (w+2 < words ? w+2 : w+2-words) : (w+2)%words;
              uint next=codes[start+w2];
              uint stream=(pair<<shift)|(next>>(16-shift));
              for(uint k=0;k<4;k++) {
                uint state=stream>>(16-k*bits);
                weights[k]=float(lut[table+((state*a0>>10)&63)+((state*a1>>10)&63)]);
              }
            }
            weights*=gain;
            for(uint j=0;j<length;j++) {
              uint i=slots[j]*n+c;
              // The rotation writes a fresh contiguous buffer. Both
              // the slot stride and the column are multiples of four.
              float4 input=batch==1 ? reinterpret_cast<const device float4 *>(x)[i/4]
                                    : float4(x[i],x[i+1],x[i+2],x[i+3]);
              sums[j]+=dot(weights,input);
            }
          }
        }
        for(uint j=0;j<length;j++) {
          float total=simd_sum(sums[j]);
          if(lane==0) result[slots[j]*m+r]=total;
        }
        """)
  }
}
