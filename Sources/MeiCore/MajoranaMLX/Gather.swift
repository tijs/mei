import Foundation
import MLX

/// One threadgroup per requested row. Each thread decodes one column
/// across all nine chunks, so no expanded vocabulary table is needed.
struct PackedGather {
  private let buffers: [MLXArray]
  private static let kernel = MLXFast.metalKernel(
    name: "mei_majorana_gather",
    inputNames: ["codes", "rows", "desc", "scale", "signs", "lut", "basis", "ids"],
    outputNames: ["result"],
    source: """
      uint row = threadgroup_position_in_grid.x;
      uint col = thread_position_in_threadgroup.x;
      uint id = min(ids[row], 201023u);
      uint start = rows[2*id];
      uint d = 8*rows[2*id+1];
      uint bits = desc[d+1];
      uint words = 16*bits;
      uint pos = col*bits;
      uint w = pos/16;
      float hat[9];
      for (uint k=0; k<9; k++) {
          uint base = start + k*words;
          uint pair = (uint(codes[base+w]) << 16) | uint(codes[base+(w+1)%words]);
          uint state = (pair >> (16-pos%16)) & 65535u;
          uint a = ((state*desc[d+4]) >> 10) & 63u;
          uint b = ((state*desc[d+5]) >> 10) & 63u;
          hat[k] = float(lut[desc[d+3]+a+b])*float(scale[id]);
      }
      threadgroup float tile[2304];
      for (uint j=0; j<9; j++) {
          float acc = 0;
          for (uint k=0; k<9; k++) acc = fma(basis[k*9+j], hat[k], acc);
          tile[j*256+col] = acc;
      }
      for (uint h=1; h<256; h*=2) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          // Each pair has a single writer. All lanes meet the barrier.
          if ((col & h) == 0) {
              for (uint j=0; j<9; j++) {
                  uint i = j*256+col;
                  float a = tile[i], b = tile[i+h];
                  tile[i] = a+b;
                  tile[i+h] = a-b;
              }
          }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j=0; j<9; j++) {
          uint i = j*256+col;
          bool plus = (signs[i/8] & (128u >> (i%8))) != 0;
          result[row*2304+i] = tile[i]*(plus ? 0.0625f : -0.0625f);
      }
      """)
  init(_ table: Embedding, directory: Directory) throws {
    try table.inventory(directory)
    let data = table.data
    buffers = [
      MLXArray(data[table.codes], type: UInt16.self),
      MLXArray(data[table.rows], type: UInt32.self),
      MLXArray(data[table.desc], type: UInt32.self),
      MLXArray(data[table.scale], type: Float16.self),
      MLXArray(data[table.signs], type: UInt8.self),
      MLXArray(data[table.lut], type: Float16.self),
      MLXArray(Embedding.basis),
    ]
  }
  func callAsFunction(_ ids: MLXArray) -> MLXArray {
    let flat = ids.flattened().asType(.uint32)
    let indices = ids.size == 1 ? concatenated([flat, flat]) : flat
    return Self.kernel(
      buffers + [indices], grid: (ids.size * 256, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [[ids.size, Embedding.width]], outputDTypes: [.float32])[0]
  }
}
