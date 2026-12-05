import type { Box, Detection, StickerProposal } from "./detector";

export interface StickerGroup extends StickerProposal {
  proposalCount: number;
  belowGateCount: number;
  colorWeights: number[];
}

function overlaps(a: Box, b: Box): boolean {
  const intersection = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
  return union > 0 && intersection / union >= 0.35;
}

function sameSticker(seed: Detection, proposal: Detection): boolean {
  const a = seed.box;
  const b = proposal.box;
  const shortSide = Math.min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]);
  return Math.hypot(seed.x - proposal.x, seed.y - proposal.y) <= 0.28 * shortSide &&
    overlaps(a, b);
}

export function withStickerPoints(detections: readonly Detection[], stickers: readonly Detection[]): Detection[] {
  return [...stickers, ...detections.filter(point => point.classId < 3)];
}

/** Keep rows aligned with the sticker positions supplied to the pose fitter. */
export function searchColorWeights(detections: readonly Detection[]): (number[] | null)[] | undefined {
  const weights = detections.filter(detection => detection.classId >= 3)
    .map(detection => detection.colorWeights ?? null);
  return weights.some(weight => weight !== null) ? weights : undefined;
}

/** Only admitted proposals seed groups. Additional evidence must match an
 * existing seed. Per-color maxima avoid counting duplicate proposals as votes.
 */
export function groupStickerProposals(
  proposals: readonly StickerProposal[],
  evidence: readonly StickerProposal[],
): StickerGroup[] {
  const groups: { seed: StickerProposal; count: number; belowGateCount: number; scores: number[] }[] = [];
  for (const proposal of [...proposals].sort((a, b) => b.score - a.score)) {
    const group = groups.find(({ seed }) => sameSticker(seed, proposal));
    if (group) {
      group.count++;
      group.scores = group.scores.map((score, index) => Math.max(score, proposal.colorScores[index]));
    } else {
      groups.push({ seed: proposal, count: 1, belowGateCount: 0, scores: [...proposal.colorScores] });
    }
  }
  for (const proposal of evidence) {
    const group = groups.find(({ seed }) => sameSticker(seed, proposal));
    if (!group) continue;
    group.count++;
    group.belowGateCount++;
    group.scores = group.scores.map((score, index) => Math.max(score, proposal.colorScores[index]));
  }
  return groups.map(({ seed, count, belowGateCount, scores }) => {
    const total = scores.reduce((sum, score) => sum + score, 0);
    return { ...seed, colorScores: scores, proposalCount: count, belowGateCount,
      colorWeights: scores.map(score => total > 0 ? score / total : 0) };
  });
}
