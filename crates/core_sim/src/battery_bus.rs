use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BatteryError {
    #[error("invalid battery parameter '{param}': must be finite and in valid range")]
    InvalidParameter { param: &'static str },
    #[error("non-finite battery state encountered in {stage}")]
    NonFinite { stage: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatteryParams {
    pub nominal_capacity_wh: f64,
    /// Open-circuit voltage at State-of-Charge (SoC) = 1.0 [V].
    pub v_full_v: f64,
    /// Open-circuit voltage at SoC = 0.0 [V].
    pub v_empty_v: f64,
    /// Internal pack resistance [Ohms].
    pub internal_resistance_ohm: f64,
    /// Minimum allowed bus voltage floor to avoid division singularities [V].
    pub min_bus_voltage_v: f64,
    /// Voltage below which thrust ceiling begins sagging [V].
    pub sag_throttle_start_v: f64,
    /// Voltage at which thrust ceiling hits its minimum floor [V].
    pub sag_throttle_min_v: f64,
    /// Minimum thrust ceiling multiplier under severe voltage sag in (0.0, 1.0].
    pub min_thrust_ceiling_scale: f64,
    /// Propulsion power at full thrust (thrust_norm = 1.0) [W].
    pub max_propulsion_w: f64,
}

impl BatteryParams {
    pub fn validate(&self) -> Result<(), BatteryError> {
        if !self.nominal_capacity_wh.is_finite() || self.nominal_capacity_wh <= 0.0 {
            return Err(BatteryError::InvalidParameter {
                param: "nominal_capacity_wh",
            });
        }
        if !self.v_full_v.is_finite()
            || !self.v_empty_v.is_finite()
            || self.v_full_v <= self.v_empty_v
            || self.v_empty_v <= 0.0
        {
            return Err(BatteryError::InvalidParameter {
                param: "open_circuit_voltages",
            });
        }
        if !self.internal_resistance_ohm.is_finite() || self.internal_resistance_ohm < 0.0 {
            return Err(BatteryError::InvalidParameter {
                param: "internal_resistance_ohm",
            });
        }
        if !self.min_bus_voltage_v.is_finite() || self.min_bus_voltage_v <= 0.0 {
            return Err(BatteryError::InvalidParameter {
                param: "min_bus_voltage_v",
            });
        }
        if !self.sag_throttle_start_v.is_finite()
            || !self.sag_throttle_min_v.is_finite()
            || self.sag_throttle_start_v <= self.sag_throttle_min_v
        {
            return Err(BatteryError::InvalidParameter {
                param: "sag_throttle_thresholds",
            });
        }
        if !self.min_thrust_ceiling_scale.is_finite()
            || self.min_thrust_ceiling_scale <= 0.0
            || self.min_thrust_ceiling_scale > 1.0
        {
            return Err(BatteryError::InvalidParameter {
                param: "min_thrust_ceiling_scale",
            });
        }
        if !self.max_propulsion_w.is_finite() || self.max_propulsion_w <= 0.0 {
            return Err(BatteryError::InvalidParameter {
                param: "max_propulsion_w",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BusLoadBreakdown {
    pub propulsion_w: f64,
    pub compute_w: f64,
    pub rf_tx_w: f64,
    pub total_power_w: f64,
    pub open_circuit_v: f64,
    pub sagged_voltage_v: f64,
    pub current_a: f64,
    pub thrust_ceiling_scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatteryBusState {
    /// Remaining energy in Watt-hours [Wh].
    pub remaining_wh: f64,
    /// Last computed sagged bus voltage [V].
    pub sagged_voltage_v: f64,
    /// Last computed current draw [A].
    pub current_a: f64,
}

impl BatteryBusState {
    pub const fn nominal_default() -> Self {
        Self {
            remaining_wh: 120.0,
            sagged_voltage_v: 25.2,
            current_a: 0.0,
        }
    }

    pub fn new(params: &BatteryParams) -> Result<Self, BatteryError> {
        params.validate()?;
        Ok(Self {
            remaining_wh: params.nominal_capacity_wh,
            sagged_voltage_v: params.v_full_v,
            current_a: 0.0,
        })
    }

    pub fn soc(&self, params: &BatteryParams) -> f64 {
        (self.remaining_wh / params.nominal_capacity_wh).clamp(0.0, 1.0)
    }

    pub fn open_circuit_voltage(&self, params: &BatteryParams) -> f64 {
        let s = self.soc(params);
        params.v_empty_v + (params.v_full_v - params.v_empty_v) * s
    }

    pub fn compute_thrust_ceiling_scale(&self, params: &BatteryParams, v_sag: f64) -> f64 {
        if v_sag >= params.sag_throttle_start_v {
            1.0
        } else if v_sag <= params.sag_throttle_min_v {
            params.min_thrust_ceiling_scale
        } else {
            let frac = (v_sag - params.sag_throttle_min_v)
                / (params.sag_throttle_start_v - params.sag_throttle_min_v);
            params.min_thrust_ceiling_scale + frac * (1.0 - params.min_thrust_ceiling_scale)
        }
    }

    /// Evaluates instantaneous coupled power, voltage sag, current, and thrust ceiling,
    /// then integrates energy depletion over `dt_s`.
    pub fn step_bus(
        &mut self,
        thrust_norm: f64,
        compute_w: f64,
        rf_tx_w: f64,
        params: &BatteryParams,
        dt_s: f64,
    ) -> Result<BusLoadBreakdown, BatteryError> {
        params.validate()?;
        if !dt_s.is_finite() || dt_s < 0.0 {
            return Err(BatteryError::InvalidParameter { param: "dt_s" });
        }
        if !thrust_norm.is_finite() || !compute_w.is_finite() || !rf_tx_w.is_finite() {
            return Err(BatteryError::NonFinite { stage: "bus_loads" });
        }
        if compute_w < 0.0 || rf_tx_w < 0.0 {
            return Err(BatteryError::InvalidParameter {
                param: "power_loads",
            });
        }

        let u = thrust_norm.clamp(0.0, 1.0);
        // Induced rotor power scales smoothly with u^1.5; floor at zero when unpowered.
        let propulsion_w = params.max_propulsion_w * u.powf(1.5);
        let total_power_w = (propulsion_w + compute_w + rf_tx_w).max(0.0);

        let v_oc = self.open_circuit_voltage(params);
        let r_int = params.internal_resistance_ohm;

        // From P = V_sag * I and V_sag = V_oc - I * R_int:
        // R_int * I^2 - V_oc * I + P = 0  =>  I = (V_oc - sqrt(V_oc^2 - 4*R_int*P)) / (2*R_int).
        let (current_a, v_sag) = if r_int <= 1e-12 {
            let v_clamped = v_oc.max(params.min_bus_voltage_v);
            let i = total_power_w / v_clamped;
            (i, v_clamped)
        } else {
            let disc = v_oc * v_oc - 4.0 * r_int * total_power_w;
            if disc >= 0.0 {
                let i = ((v_oc - disc.sqrt()) / (2.0 * r_int)).max(0.0);
                let v = (v_oc - i * r_int).max(params.min_bus_voltage_v);
                (i, v)
            } else {
                // High-load ceiling regime: clamp bus voltage to floor and compute current.
                let v = params.min_bus_voltage_v;
                let i = (v_oc - v) / r_int;
                (i.max(0.0), v)
            }
        };

        let thrust_ceiling_scale = self.compute_thrust_ceiling_scale(params, v_sag);

        // Energy removed [Wh] = Power [W] * (dt_s / 3600.0).
        let energy_used_wh = total_power_w * (dt_s / 3600.0);
        self.remaining_wh = (self.remaining_wh - energy_used_wh).max(0.0);
        self.sagged_voltage_v = v_sag;
        self.current_a = current_a;

        if !self.remaining_wh.is_finite()
            || !self.sagged_voltage_v.is_finite()
            || !self.current_a.is_finite()
        {
            return Err(BatteryError::NonFinite {
                stage: "battery_step",
            });
        }

        Ok(BusLoadBreakdown {
            propulsion_w,
            compute_w,
            rf_tx_w,
            total_power_w,
            open_circuit_v: v_oc,
            sagged_voltage_v: v_sag,
            current_a,
            thrust_ceiling_scale,
        })
    }
}
