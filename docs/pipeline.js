// JavaScript version of nightvision/pipeline.py, using OpenCV.js.
// Same steps: grayscale -> blur -> CLAHE -> frame subtraction -> threshold
// -> morphology -> edge detection -> overlay.

export const DETECTORS = ["canny", "canny+laplacian", "sobel", "prewitt", "roberts", "laplacian"];

export const DEFAULTS = {
  blur: 7, useClahe: true, clipLimit: 2.0, frameGap: 4, diffThresh: 15,
  useMorph: true, morphKsize: 3, dilateIter: 3, cannyLow: 30, cannyHigh: 90, detector: "canny",
};

export class MotionHighlighter {
  constructor(cv) {
    this.cv = cv;
    this.history = [];
  }

  reset() {
    this.history.forEach((m) => m.delete());
    this.history = [];
  }

  #preprocess(rgba, p) {
    const cv = this.cv;
    const gray = new cv.Mat();
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    if (p.blur >= 3) cv.GaussianBlur(gray, gray, new cv.Size(p.blur, p.blur), 0, 0, cv.BORDER_DEFAULT);
    if (!p.useClahe) return gray;
    const out = new cv.Mat();
    const clahe = new cv.CLAHE(p.clipLimit, new cv.Size(8, 8));
    clahe.apply(gray, out);
    clahe.delete();
    gray.delete();
    return out;
  }

  #motionMask(prev, gray, p) {
    const cv = this.cv;
    const mask = new cv.Mat();
    cv.absdiff(prev, gray, mask);
    cv.threshold(mask, mask, p.diffThresh, 255, cv.THRESH_BINARY);
    if (p.useMorph) {
      const kernel = cv.Mat.ones(p.morphKsize, p.morphKsize, cv.CV_8U);
      const anchor = new cv.Point(-1, -1);
      const border = cv.morphologyDefaultBorderValue();
      cv.morphologyEx(mask, mask, cv.MORPH_OPEN, kernel, anchor, 1, cv.BORDER_CONSTANT, border);
      if (p.dilateIter > 0) cv.dilate(mask, mask, kernel, anchor, p.dilateIter, cv.BORDER_CONSTANT, border);
      kernel.delete();
    }
    return mask;
  }

  // Scale a gradient image to 0..255 and threshold it with Otsu's method.
  #binarise(magnitude) {
    const cv = this.cv;
    const scaled = new cv.Mat();
    const edges = new cv.Mat();
    cv.normalize(magnitude, scaled, 0, 255, cv.NORM_MINMAX, cv.CV_8U);
    cv.threshold(scaled, edges, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    scaled.delete();
    return edges;
  }

  #gradient(gray, kernelX, kernelY) {
    const cv = this.cv;
    const gx = new cv.Mat(), gy = new cv.Mat(), mag = new cv.Mat();
    const anchor = new cv.Point(-1, -1);
    cv.filter2D(gray, gx, cv.CV_32F, kernelX, anchor, 0, cv.BORDER_DEFAULT);
    cv.filter2D(gray, gy, cv.CV_32F, kernelY, anchor, 0, cv.BORDER_DEFAULT);
    cv.magnitude(gx, gy, mag);
    const edges = this.#binarise(mag);
    [gx, gy, mag, kernelX, kernelY].forEach((m) => m.delete());
    return edges;
  }

  #laplacian(gray) {
    const cv = this.cv;
    const lap = new cv.Mat(), abs = new cv.Mat();
    cv.Laplacian(gray, lap, cv.CV_32F, 3, 1, 0, cv.BORDER_DEFAULT);
    cv.convertScaleAbs(lap, abs, 1, 0);
    const edges = this.#binarise(abs);
    lap.delete(); abs.delete();
    return edges;
  }

  detectEdges(gray, p) {
    const cv = this.cv;
    const k = (rows, cols, values) => cv.matFromArray(rows, cols, cv.CV_32F, values);
    switch (p.detector) {
      case "sobel":
        return this.#gradient(gray, k(3, 3, [-1, 0, 1, -2, 0, 2, -1, 0, 1]), k(3, 3, [-1, -2, -1, 0, 0, 0, 1, 2, 1]));
      case "prewitt":
        return this.#gradient(gray, k(3, 3, [-1, 0, 1, -1, 0, 1, -1, 0, 1]), k(3, 3, [-1, -1, -1, 0, 0, 0, 1, 1, 1]));
      case "roberts":
        return this.#gradient(gray, k(2, 2, [1, 0, 0, -1]), k(2, 2, [0, 1, -1, 0]));
      case "laplacian":
        return this.#laplacian(gray);
      case "canny+laplacian": {
        const canny = new cv.Mat();
        cv.Canny(gray, canny, p.cannyLow, p.cannyHigh, 3, false);
        const lap = this.#laplacian(gray);
        cv.bitwise_or(canny, lap, canny);
        lap.delete();
        return canny;
      }
      default: {
        const canny = new cv.Mat();
        cv.Canny(gray, canny, p.cannyLow, p.cannyHigh, 3, false);
        return canny;
      }
    }
  }

  /**
   * Process one RGBA frame. Returns { out, flagged } where `out` is a new RGBA
   * Mat (the caller must delete it) and `flagged` is the share of pixels marked
   * as motion (0..1).
   */
  process(rgba, p) {
    const cv = this.cv;
    const gap = Math.max(1, p.frameGap);
    const gray = this.#preprocess(rgba, p);
    const out = rgba.clone();

    if (this.history.length && (this.history[0].rows !== gray.rows || this.history[0].cols !== gray.cols)) this.reset();
    if (this.history.length < gap) {
      this.history.push(gray);
      return { out, flagged: 0 };
    }
    while (this.history.length > gap) this.history.shift().delete();

    const mask = this.#motionMask(this.history[0], gray, p);
    const edges = this.detectEdges(gray, p);
    cv.bitwise_and(edges, mask, edges);                       // keep only edges of moving parts
    out.setTo(new cv.Scalar(255, 0, 0, 255), edges);          // red edges

    const flagged = cv.countNonZero(mask) / (mask.rows * mask.cols);
    const contours = new cv.MatVector(), hierarchy = new cv.Mat();
    cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    cv.drawContours(out, contours, -1, new cv.Scalar(0, 255, 0, 255), 1, cv.LINE_8, hierarchy, 0);   // green outline

    [mask, edges, contours, hierarchy].forEach((m) => m.delete());
    this.history.push(gray);
    this.history.shift().delete();
    return { out, flagged };
  }
}

// ---- generated low-light scene, same idea as nightvision/synthetic.py ----

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const SCENES = {
  human: { h: 60, w: 26, speed: 4, contrast: 28 },
  wildlife: { h: 18, w: 28, speed: 1.5, contrast: 14 },
  static: null,
};

export class DemoScene {
  constructor(kind = "human", width = 320, height = 240, seed = 7) {
    this.kind = kind; this.width = width; this.height = height; this.t = 0;
    const rand = mulberry32(seed);
    this.gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
    this.background = new Float32Array(width * height);
    const waves = Array.from({ length: 4 }, () => [rand() * 0.05 + 0.01, rand() * 0.05 + 0.01, rand() * 6.28]);
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      let v = 0;
      for (const [fx, fy, ph] of waves) v += Math.sin(x * fx + y * fy + ph);
      this.background[y * width + x] = 22 + 2.5 * v;
    }
    const cfg = SCENES[kind];
    if (cfg) {
      this.texture = Float32Array.from({ length: cfg.w * cfg.h }, () => 6 * this.gauss());
      this.y0 = Math.floor(height / 2 - cfg.h / 2);
    }
    this.image = new ImageData(width, height);
  }

  // Next frame as ImageData: dark background + optional moving object + sensor noise.
  next() {
    const { width, height, background, image } = this;
    const cfg = SCENES[this.kind];
    const frame = Float32Array.from(background);
    if (cfg) {
      const x0 = Math.floor(10 + cfg.speed * this.t) % (width - cfg.w);
      const y0 = this.y0 + Math.round(4 * Math.sin(this.t / 6));
      for (let y = 0; y < cfg.h; y++) for (let x = 0; x < cfg.w; x++) {
        frame[(y0 + y) * width + x0 + x] += cfg.contrast + this.texture[y * cfg.w + x];
      }
    }
    const data = image.data;
    for (let i = 0; i < frame.length; i++) {
      const v = Math.max(0, Math.min(255, frame[i] + 5 * this.gauss()));
      data[4 * i] = data[4 * i + 1] = data[4 * i + 2] = v;
      data[4 * i + 3] = 255;
    }
    this.t += 1;
    return image;
  }
}
