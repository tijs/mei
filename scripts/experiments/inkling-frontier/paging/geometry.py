"""Standalone format geometry. No live cache compatibility is implied."""
from dataclasses import dataclass


def visit_leaders(config):
    t = config["text_config"]
    loop = t["loop_config"]
    lo, hi = loop["core_start"], loop["core_end"]
    schedule = [*range(lo), *list(range(lo, hi)) * loop["num_passes"],
                *range(hi, t["num_hidden_layers"])]
    leaders = {}
    return {visit: leaders.setdefault(layer, visit)
            for visit, layer in enumerate(schedule) if layer not in t["local_layer_ids"]}


@dataclass(frozen=True)
class PageGeometry:
    heads: int = 8
    width: int = 128
    tokens: int = 1024
    native_scalar_bytes: int = 2

    def ledger(self, far_pages, native_pages, value_bits, *, rotated_keys=False, slots=4,
               visits=8, budget=24, tail_tokens=0, alignment=1):
        if (self.width != 128 or self.heads < 1 or self.tokens < 1 or
                self.native_scalar_bytes < 1 or min(far_pages, native_pages, slots, budget) < 0
                or visits < 1 or alignment < 1 or not 0 <= tail_tokens < self.tokens):
            raise ValueError("invalid page geometry")
        rows = self.heads * self.tokens
        native_head = self.width * self.native_scalar_bytes
        value_head = {3: 50, 4: 72, None: native_head}[value_bits]
        key_head = 72 if rotated_keys else native_head
        native_page = 2 * native_head * rows
        raw_far = (key_head + value_head) * rows
        padding = -raw_far % alignment
        far_page = raw_far + padding
        picked = min(budget, far_pages)
        return {
            "far_key_page": key_head * rows,
            "far_value_page": value_head * rows,
            "far_page_padding": padding,
            "native_page": native_page,
            "total_spill": visits * (far_pages * far_page + native_pages * native_page),
            "all_native_spill": visits * (far_pages + native_pages) * native_page,
            "decode_read": visits * (picked * far_page + native_pages * native_page),
            "resident_tail": visits * tail_tokens * self.heads * 2 * native_head,
            "separate_packed_input_scratch": min(slots, picked) * far_page,
            "separate_native_output_scratch": min(slots, picked) * native_page,
        }
