use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::packets::{CameraEvent, EventBatch, EventPolarity};
use crate::rng::DeterministicRng;
use crate::time::SimTimeNs;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EventCameraError {
    #[error("invalid event camera parameter '{param}'")]
    InvalidParameter { param: &'static str },
    #[error("non-finite value in event camera stage '{stage}'")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EventCameraParams {
    pub sensor_id: u32,
    pub width: u16,
    pub height: u16,
    /// Nominal log-intensity contrast threshold [ln units].
    pub nominal_contrast_threshold_ln: f64,
    /// Relative per-pixel threshold mismatch standard deviation [fraction].
    pub threshold_mismatch_std: f64,
    /// Minimum refractory time between events on the same pixel [ns].
    pub refractory_period_ns: u64,
    /// Background activity (BGA) spontaneous noise rate per pixel [Hz].
    pub background_rate_hz_per_pixel: f64,
    /// Fraction of pixels acting as hot pixels emitting bursty polarity events [0.0, 1.0].
    pub hot_pixel_fraction: f64,
    /// Hot pixel firing rate [Hz].
    pub hot_pixel_rate_hz: f64,
}

impl EventCameraParams {
    /// Hardware-inspired profile modeled after Prophesee IMX636 / EVK4 class sensors.
    pub const fn evk4_profile(sensor_id: u32) -> Self {
        Self {
            sensor_id,
            width: 1280,
            height: 720,
            nominal_contrast_threshold_ln: 0.22,
            threshold_mismatch_std: 0.08,
            refractory_period_ns: 20_000, // 20 us
            background_rate_hz_per_pixel: 0.15,
            hot_pixel_fraction: 0.0005,
            hot_pixel_rate_hz: 120.0,
        }
    }

    /// Hardware-inspired profile modeled after iniVation DVXplorer class sensors.
    pub const fn dvxplorer_profile(sensor_id: u32) -> Self {
        Self {
            sensor_id,
            width: 640,
            height: 480,
            nominal_contrast_threshold_ln: 0.26,
            threshold_mismatch_std: 0.10,
            refractory_period_ns: 50_000, // 50 us
            background_rate_hz_per_pixel: 0.25,
            hot_pixel_fraction: 0.0008,
            hot_pixel_rate_hz: 90.0,
        }
    }

    pub fn validate(&self) -> Result<(), EventCameraError> {
        if self.width == 0
            || self.height == 0
            || !self.nominal_contrast_threshold_ln.is_finite()
            || self.nominal_contrast_threshold_ln <= 1e-6
            || !self.threshold_mismatch_std.is_finite()
            || self.threshold_mismatch_std < 0.0
            || self.refractory_period_ns == 0
            || !self.background_rate_hz_per_pixel.is_finite()
            || self.background_rate_hz_per_pixel < 0.0
            || !self.hot_pixel_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.hot_pixel_fraction)
            || !self.hot_pixel_rate_hz.is_finite()
            || self.hot_pixel_rate_hz < 0.0
        {
            return Err(EventCameraError::InvalidParameter {
                param: "event_camera_params",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrobeAttackSource {
    /// Center pixel coordinate `(x, y)` of optical strobe projection on image plane.
    pub center_x: f64,
    pub center_y: f64,
    /// Angular/pixel radius of optical glare / strobe footprint.
    pub radius_px: f64,
    /// Instantaneous log-intensity modulation amplitude [ln units].
    pub log_intensity_delta: f64,
    pub polarity: EventPolarity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventCameraState {
    pub last_log_intensity: Vec<f64>,
    pub last_event_time_ns: Vec<u64>,
    pub pixel_threshold_on: Vec<f64>,
    pub pixel_threshold_off: Vec<f64>,
    pub is_hot_pixel: Vec<bool>,
}

impl EventCameraState {
    pub fn new(
        params: &EventCameraParams,
        rng: &mut DeterministicRng,
    ) -> Result<Self, EventCameraError> {
        params.validate()?;
        let pixel_count = (params.width as usize) * (params.height as usize);
        let mut last_log_intensity = vec![0.0_f64; pixel_count];
        let mut last_event_time_ns = vec![0_u64; pixel_count];
        let mut pixel_threshold_on = vec![params.nominal_contrast_threshold_ln; pixel_count];
        let mut pixel_threshold_off = vec![params.nominal_contrast_threshold_ln; pixel_count];
        let mut is_hot_pixel = vec![false; pixel_count];

        for idx in 0..pixel_count {
            let u1 = rng.next_f64_unit().max(1e-15);
            let u2 = rng.next_f64_unit();
            let z_on = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();

            let u3 = rng.next_f64_unit().max(1e-15);
            let u4 = rng.next_f64_unit();
            let z_off = (-2.0 * u3.ln()).sqrt() * (2.0 * std::f64::consts::PI * u4).cos();

            let th_on = (params.nominal_contrast_threshold_ln
                * (1.0 + params.threshold_mismatch_std * z_on))
                .max(0.02);
            let th_off = (params.nominal_contrast_threshold_ln
                * (1.0 + params.threshold_mismatch_std * z_off))
                .max(0.02);

            pixel_threshold_on[idx] = th_on;
            pixel_threshold_off[idx] = th_off;
            last_log_intensity[idx] = 0.0;
            last_event_time_ns[idx] = 0;

            if rng.next_f64_unit() < params.hot_pixel_fraction {
                is_hot_pixel[idx] = true;
            }
        }

        Ok(Self {
            last_log_intensity,
            last_event_time_ns,
            pixel_threshold_on,
            pixel_threshold_off,
            is_hot_pixel,
        })
    }
}

/// Generates asynchronous `(x, y, t, p)` events over a step of `dt_s` from `current_log_intensity`
/// (length `width * height`), including per-pixel thresholds, refractory periods, hot pixels,
/// background activity, and modulated strobe attacks.
pub fn step_event_camera(
    state: &mut EventCameraState,
    current_log_intensity: &[f64],
    strobes: &[StrobeAttackSource],
    params: &EventCameraParams,
    capture_time: SimTimeNs,
    dt_s: f64,
    rng: &mut DeterministicRng,
) -> Result<EventBatch, EventCameraError> {
    params.validate()?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(EventCameraError::InvalidParameter { param: "dt_s" });
    }
    let w = params.width as usize;
    let h = params.height as usize;
    let pixel_count = w * h;
    if current_log_intensity.len() != pixel_count {
        return Err(EventCameraError::InvalidParameter {
            param: "log_intensity_len",
        });
    }

    let mut events: Vec<CameraEvent> = Vec::new();
    let bga_prob = (params.background_rate_hz_per_pixel * dt_s).clamp(0.0, 1.0);
    let hot_prob = (params.hot_pixel_rate_hz * dt_s).clamp(0.0, 1.0);
    let dt_ns = (dt_s * 1e9).round() as u64;
    let step_start_ns = capture_time.0.saturating_sub(dt_ns);

    for idx in 0..pixel_count {
        let x = (idx % w) as u16;
        let y = (idx / w) as u16;
        let xf = f64::from(x);
        let yf = f64::from(y);

        let mut log_val = current_log_intensity[idx];
        if !log_val.is_finite() {
            return Err(EventCameraError::NonFinite {
                stage: "log_intensity",
            });
        }

        for strobe in strobes {
            let dx = xf - strobe.center_x;
            let dy = yf - strobe.center_y;
            let dist_sq = dx * dx + dy * dy;
            let r_sq = strobe.radius_px * strobe.radius_px;
            if r_sq > 0.0 && dist_sq <= r_sq {
                let falloff = 1.0 - (dist_sq.sqrt() / strobe.radius_px);
                log_val += strobe.log_intensity_delta * falloff;
            }
        }

        let prev_logged = state.last_log_intensity[idx];
        let diff = log_val - prev_logged;

        let prev_t_ns = state.last_event_time_ns[idx];
        let can_fire_refractory = prev_t_ns == 0
            || capture_time.0.saturating_sub(prev_t_ns) >= params.refractory_period_ns;

        let mut emitted_polarity: Option<EventPolarity> = None;
        let mut event_time_ns = capture_time.0;

        if can_fire_refractory {
            let th_on = state.pixel_threshold_on[idx];
            let th_off = state.pixel_threshold_off[idx];
            let spontaneous_hit = (state.is_hot_pixel[idx] && rng.next_f64_unit() < hot_prob)
                || (bga_prob > 0.0 && rng.next_f64_unit() < bga_prob);

            if diff >= th_on {
                let steps_triggered = (diff / th_on).floor().max(1.0) as u64;
                state.last_log_intensity[idx] = prev_logged + (steps_triggered as f64) * th_on;
                emitted_polarity = Some(EventPolarity::On);
            } else if diff <= -th_off {
                let steps_triggered = ((-diff) / th_off).floor().max(1.0) as u64;
                state.last_log_intensity[idx] = prev_logged - (steps_triggered as f64) * th_off;
                emitted_polarity = Some(EventPolarity::Off);
            } else if spontaneous_hit {
                emitted_polarity = Some(if rng.next_f64_unit() >= 0.5 {
                    EventPolarity::On
                } else {
                    EventPolarity::Off
                });
                state.last_log_intensity[idx] = log_val;
            }
        }

        if let Some(pol) = emitted_polarity {
            if dt_ns > 0 {
                let jitter_ns = ((rng.next_f64_unit() * (dt_ns as f64)) as u64).min(dt_ns);
                event_time_ns = step_start_ns.saturating_add(jitter_ns);
            }
            state.last_event_time_ns[idx] = event_time_ns;
            events.push(CameraEvent {
                x,
                y,
                timestamp: SimTimeNs(event_time_ns),
                polarity: pol,
            });
        }
    }

    events.sort_by_key(|e| e.timestamp.0);

    Ok(EventBatch {
        sensor_id: params.sensor_id,
        capture_time,
        dropped_count: 0,
        events,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeMode {
    /// Low-power sparse event trigger mode (tight event cap, low compute watts).
    LowWattSparse,
    /// High-power spoof/decoy discrimination mode (higher event cap, higher compute watts).
    HighWattDiscrimination,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ComputeBudgetParams {
    pub low_watt_budget_w: f64,
    pub high_watt_budget_w: f64,
    /// Maximum events processed per step in LowWattSparse mode.
    pub max_events_low_watt: usize,
    /// Maximum events processed per step in HighWattDiscrimination mode.
    pub max_events_high_watt: usize,
    /// Base processing latency when within budget [ns].
    pub base_processing_latency_ns: u64,
    /// Additional overload processing latency injected when event rate exceeds budget [ns].
    pub overload_penalty_latency_ns: u64,
}

impl ComputeBudgetParams {
    pub fn validate(&self) -> Result<(), EventCameraError> {
        if !self.low_watt_budget_w.is_finite()
            || self.low_watt_budget_w <= 0.0
            || !self.high_watt_budget_w.is_finite()
            || self.high_watt_budget_w < self.low_watt_budget_w
            || self.max_events_low_watt == 0
            || self.max_events_high_watt < self.max_events_low_watt
        {
            return Err(EventCameraError::InvalidParameter {
                param: "compute_budget_params",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProcessedEventResult {
    pub mode: ComputeMode,
    pub active_compute_watts: f64,
    pub processing_latency_ns: u64,
    pub dropped_excess_events: u64,
}

/// Enforces hard event-rate cap per compute mode, dropping excess events under strobe/clutter
/// floods and adding overload processing latency when saturated.
pub fn enforce_compute_event_budget(
    batch: &mut EventBatch,
    mode: ComputeMode,
    budget: &ComputeBudgetParams,
) -> Result<ProcessedEventResult, EventCameraError> {
    budget.validate()?;

    let (cap, watts) = match mode {
        ComputeMode::LowWattSparse => (budget.max_events_low_watt, budget.low_watt_budget_w),
        ComputeMode::HighWattDiscrimination => {
            (budget.max_events_high_watt, budget.high_watt_budget_w)
        }
    };

    let total_in = batch.events.len();
    let dropped_now = if total_in > cap {
        let excess = total_in - cap;
        batch.events.truncate(cap);
        excess as u64
    } else {
        0
    };

    batch.dropped_count = batch.dropped_count.saturating_add(dropped_now);
    let latency_ns = if dropped_now > 0 {
        budget
            .base_processing_latency_ns
            .saturating_add(budget.overload_penalty_latency_ns)
    } else {
        budget.base_processing_latency_ns
    };

    Ok(ProcessedEventResult {
        mode,
        active_compute_watts: watts,
        processing_latency_ns: latency_ns,
        dropped_excess_events: dropped_now,
    })
}
