// Opt-in, session-local frame interval sampling. No simulation or render authority.
export type FrameMetrics = { samples: number; p50: number; p95: number; p99: number; fps: number; calls: number; triangles: number; geometries: number; textures: number; width: number; height: number };
export type RenderCounters = Pick<FrameMetrics, 'calls'|'triangles'|'geometries'|'textures'|'width'|'height'>;
export class FrameMetricsWindow {
  private values = new Float64Array(240);
  private count = 0;
  private elapsed = 0;
  reset(): void { this.count = 0; this.elapsed = 0; }
  sample(seconds: number, counters: () => RenderCounters): FrameMetrics | undefined {
    if (!Number.isFinite(seconds) || seconds <= 0 || seconds > .25) { this.reset(); return; }
    this.values[this.count++] = seconds * 1000;
    this.elapsed += seconds;
    if (this.elapsed < 2 && this.count < this.values.length) return;
    const sorted = this.values.slice(0, this.count).sort();
    const q = (p: number) => sorted[Math.ceil(p * sorted.length) - 1];
    const result = {samples: this.count, p50:q(.5), p95:q(.95), p99:q(.99), fps:this.count/this.elapsed, ...counters()};
    this.reset();
    return result;
  }
}
