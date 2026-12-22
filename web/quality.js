// Auto quality: which of two levers holds the frame rate. The render
// resolution answers at once but blurs everything, and it only helps where
// pixels are what costs; with millions of small splats the time often goes
// into the vertices, and half the resolution then bought a tenth. So a first
// cut in resolution is small and is measured; when it did not pay it is
// taken back and the level-of-detail distance is shortened instead.

const BUDGET_MS = 33.3;
const SCALE_MIN = 0.5, BASE_MIN = 3;
const FIRST_CUT = 0.8;           // the measured cut
const PAYS = 0.35;               // of the saving its pixels would give
const PROBE_MS = 700;            // for the smoothed frame time to follow
const FORGET_MS = 20000;         // then resolution may be tried again

export class Quality {
  constructor(scale = 1) {
    this.scale = scale;            // of the canvas's own resolution
    this.pays = null;              // whether resolution helps: null not known
    this.probe = null;             // {scale, ms, wait}: a cut being measured
    this.frameMs = 16;             // smoothed frame time
    this.over = 0; this.tick = 0; this.hold = 0; this.slow = 0; this.quick = 0; this.forget = 0;
  }

  /** One frame of `dt` ms, with the detail distance `base` in use and the
   *  one the user set. Returns the new base and a note when something moved. */
  step(dt, base, user) {
    this.frameMs += (dt - this.frameMs) * 0.1;
    if (this.forget > 0 && (this.forget -= dt) <= 0) this.pays = null;
    if (this.probe) return { base, note: this.measure(dt) };
    // A detail step re-sorts cells and is a spike itself.
    if (this.hold > 0) { this.hold -= dt; this.over = 0; return { base, note: null }; }

    this.over = dt > BUDGET_MS * 1.5 ? this.over + 1 : 0;
    this.slow = this.frameMs > BUDGET_MS * 1.05 ? this.slow + dt : 0;
    this.quick = this.frameMs < BUDGET_MS * 0.6 ? this.quick + dt : 0;
    this.tick += dt;
    const panic = this.over >= 5;            // five frames in a row far over
    if (!panic && this.tick < 250) return { base, note: null };
    this.tick = 0;

    // Pixel cost goes with scale squared: the scale that lands at 90%.
    const fit = Math.min(1, Math.max(SCALE_MIN, this.scale * Math.sqrt(BUDGET_MS * 0.9 / Math.max(this.frameMs, 1))));
    const low = Math.min(BASE_MIN, user);
    if (panic || this.slow > 0) {
      const room = this.scale > SCALE_MIN + 1e-3;
      if (room && this.pays === null) {
        this.probe = { scale: this.scale, ms: Math.max(this.frameMs, panic ? dt : 0), wait: PROBE_MS };
        this.scale = Math.max(SCALE_MIN, this.scale * FIRST_CUT);
        this.over = 0;
        return { base, note: this.percent() };
      }
      if (room && this.pays) {
        this.scale = Math.max(SCALE_MIN, this.scale + 0.8 * (fit - this.scale));
        this.over = 0;
        return { base, note: this.percent() };
      }
      if (!room && this.pays && base > low && this.slow > 800) {
        // All of it given and still over: what seemed to pay was something
        // else ending (a load, a rebuild). Sharp again, and the other lever.
        this.pays = false; this.forget = FORGET_MS;
        this.scale = 1; this.slow = 0;
        return { base, note: 'resolution kept: it was not what cost' };
      }
      if (base > low) {
        if (this.slow < (this.pays === false ? 300 : 1500)) return { base, note: null };
        this.hold = 1500; this.slow = 0;
        const to = Math.max(low, base - 1);
        return { base: to, note: `detail from ${to.toFixed(1)} tiles to keep up` };
      }
      if (room && this.slow > 1500) {        // nothing else is left
        this.scale = Math.max(SCALE_MIN, this.scale * FIRST_CUT);
        return { base, note: this.percent() };
      }
    } else if (this.frameMs < BUDGET_MS * 0.85) {
      if (this.scale < 1) {
        this.scale = Math.min(1, this.scale + Math.max(0.02, 0.5 * (fit - this.scale)));
        return { base, note: this.scale >= 1 ? 'full resolution' : this.percent() };
      }
      if (this.quick > 4000 && base < user) {
        this.hold = 3000; this.quick = 0;
        const to = Math.min(user, base + 1);
        return { base: to, note: `detail restored to ${to.toFixed(1)} tiles` };
      }
    }
    return { base, note: null };
  }

  measure(dt) {
    const p = this.probe;
    if ((p.wait -= dt) > 0) return null;
    this.probe = null;
    const saved = (p.ms - this.frameMs) / p.ms, pixels = 1 - (this.scale / p.scale) ** 2;
    this.pays = saved > PAYS * pixels;
    this.forget = FORGET_MS;
    if (this.pays) return null;
    this.scale = p.scale;
    return 'resolution kept: it was not what cost';
  }

  percent() { return `resolution ${Math.round(this.scale * 100)}%`; }

  /** Full resolution and nothing learnt, for measurements and when off. */
  reset() {
    this.scale = 1; this.pays = null; this.probe = null;
    this.over = this.tick = this.hold = this.slow = this.quick = this.forget = 0;
  }
}
