#!/usr/bin/env python3
"""Compare primary alignments between align-gpu and a reference aligner (bwa-mem2 / minimap2)."""
import subprocess
import sys

def load_primary(path):
    """Return dict[(qname, mate)] -> (rname, pos, is_rev, mapq, is_proper, has_indel, is_mapped)."""
    cmd = ["samtools", "view", "-F", "2304", path] # exclude secondary (256) + supplementary (2048)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    recs = {}
    for line in p.stdout:
        parts = line.split("\t", 7)
        qname = parts[0]
        flag = int(parts[1])
        mate = 1 if (flag & 64) else (2 if (flag & 128) else 1)
        mapped = (flag & 4) == 0
        proper = (flag & 2) != 0
        rev = 1 if (flag & 16) else 0
        rname = parts[2]
        pos = int(parts[3])
        mapq = int(parts[4])
        cigar = parts[5]
        has_indel = ("I" in cigar) or ("D" in cigar)
        recs[(qname, mate)] = (rname, pos, rev, mapq, proper, has_indel, mapped)
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"samtools view failed on {path}")
    return recs

def main():
    if len(sys.argv) < 3:
        print("Usage: eval_concordance.py <ref.bam> <gpu.bam> [label]")
        sys.exit(1)
    ref_path, gpu_path = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else "ref vs gpu"

    ref = load_primary(ref_path)
    gpu = load_primary(gpu_path)

    total = len(ref)
    ref_mapped = gpu_mapped = both_mapped = 0
    ref_proper = gpu_proper = 0
    ref_mq20 = gpu_mq20 = 0
    concord_all_20bp = concord_all_5bp = 0
    concord_mq20_20bp = concord_mq20_5bp = 0
    ref_mq20_gpu_mapped = 0
    gpu_mq20_agree = 0
    ref_indel_mq20 = gpu_indel_recalled = 0

    for key, r in ref.items():
        g = gpu.get(key)
        if g is None:
            continue
        rr, rp, rrev, rmq, rpr, rind, rmap = r
        gr, gp, grev, gmq, gpr, gind, gmap = g
        if rmap: ref_mapped += 1
        if gmap: gpu_mapped += 1
        if rpr:  ref_proper += 1
        if gpr:  gpu_proper += 1
        if rmq >= 20: ref_mq20 += 1
        if gmq >= 20: gpu_mq20 += 1

        agree20 = (rmap and gmap and rr == gr and rrev == grev and abs(rp - gp) <= 20)
        agree5  = (rmap and gmap and rr == gr and rrev == grev and abs(rp - gp) <= 5)

        if rmap and gmap:
            both_mapped += 1
            if agree20: concord_all_20bp += 1
            if agree5:  concord_all_5bp += 1
        if rmap and rmq >= 20:
            if gmap: ref_mq20_gpu_mapped += 1
            if agree20: concord_mq20_20bp += 1
            if agree5:  concord_mq20_5bp += 1
            if rind:
                ref_indel_mq20 += 1
                if gind and agree20:
                    gpu_indel_recalled += 1
        if gmap and gmq >= 20 and agree20:
            gpu_mq20_agree += 1

    print(f"=== Concordance Report: {label} ({total} reads) ===")
    print(f"  Ref mapped:    {ref_mapped:8d} ({100*ref_mapped/total:6.2f}%) | Proper: {100*ref_proper/total:6.2f}% | MAPQ>=20: {100*ref_mq20/total:6.2f}%")
    print(f"  GPU mapped:    {gpu_mapped:8d} ({100*gpu_mapped/total:6.2f}%) | Proper: {100*gpu_proper/total:6.2f}% | MAPQ>=20: {100*gpu_mq20/total:6.2f}%")
    print(f"  Concordance (all both-mapped,   <=20 bp): {concord_all_20bp:8d}/{both_mapped} ({100*concord_all_20bp/max(1,both_mapped):6.2f}%)")
    print(f"  Concordance (all both-mapped,   <= 5 bp): {concord_all_5bp:8d}/{both_mapped} ({100*concord_all_5bp/max(1,both_mapped):6.2f}%)")
    print(f"  Concordance (Ref MAPQ>=20,      <=20 bp): {concord_mq20_20bp:8d}/{ref_mq20} ({100*concord_mq20_20bp/max(1,ref_mq20):6.2f}%)")
    print(f"  Concordance (Ref MAPQ>=20,      <= 5 bp): {concord_mq20_5bp:8d}/{ref_mq20} ({100*concord_mq20_5bp/max(1,ref_mq20):6.2f}%)")
    print(f"  GPU MAPQ>=20 agreement w/ Ref   <=20 bp : {gpu_mq20_agree:8d}/{gpu_mq20} ({100*gpu_mq20_agree/max(1,gpu_mq20):6.2f}%)")
    print(f"  Indel recall (Ref MAPQ>=20 I/D):          {gpu_indel_recalled:8d}/{ref_indel_mq20} ({100*gpu_indel_recalled/max(1,ref_indel_mq20):6.2f}%)")

if __name__ == "__main__":
    main()
