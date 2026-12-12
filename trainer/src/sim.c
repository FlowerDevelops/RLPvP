#include "sim.h"
#include "util.h"
#include <math.h>
#include <string.h>

static float deg2rad(float d){ return d * 0.017453292519943295f; }
static void yaw_to_dir(float yaw_deg, float *fx, float *fz){
    float r = deg2rad(yaw_deg);
    *fx = sinf(r);
    *fz = cosf(r);
}
static void clamp_arena(Fighter *f){
    if(f->x > ARENA_HALF_SIZE){ f->x = ARENA_HALF_SIZE; f->vx = 0; }
    if(f->x < -ARENA_HALF_SIZE){ f->x = -ARENA_HALF_SIZE; f->vx = 0; }
    if(f->z > ARENA_HALF_SIZE){ f->z = ARENA_HALF_SIZE; f->vz = 0; }
    if(f->z < -ARENA_HALF_SIZE){ f->z = -ARENA_HALF_SIZE; f->vz = 0; }
}

static void reset_fighter(Fighter *f, float x, float z, float yaw){
    memset(f,0,sizeof(*f));
    f->x=x; f->z=z; f->yaw_deg=yaw; f->health=MAX_HEALTH; f->on_ground=1; f->y=0; f->vy=0;
}

void sim_reset(Sim *s, unsigned int *seed, float aim_dist_scale){
    memset(s,0,sizeof(*s));
    s->seed = seed ? *seed : 1u;
    s->obs_seed = s->seed ^ 0x9E3779B9u;
    if(!s->obs_seed) s->obs_seed = 1u;
    s->aim_dist_scale = aim_dist_scale;
    float jx = (randf01(&s->seed)-0.5f)*1.0f;
    float jz = (randf01(&s->seed)-0.5f)*1.0f;
    reset_fighter(&s->a, -3.0f + jx, 0.0f + jz, 90.0f);  /* faces +X toward b */
    reset_fighter(&s->b,  3.0f - jx, 0.0f - jz, -90.0f); /* faces -X toward a */
    s->tick=0; s->done=0; s->winner=0;
    if(seed) *seed = s->seed;
}

static void fighter_step(Fighter *f, const Fighter *opp, const int act[ACT_HEADS]){
    /* Quantized mouse/aim yaw bins (deg/tick): -36,-18,-9,-3,0,+3,+9,+18,+36,
     * center index ACT_TURN_N/2 = 4. Execution matches the client: the applied
     * step is proportional to the actual angle to the opponent, capped by the
     * chosen bin magnitude (deadzone 1 deg), so nearly-aligned turns don't
     * overshoot and oscillate, while large bins allow snap flicks. */
    static const float k_turn_deg[ACT_TURN_N] = {-36.0f, -18.0f, -9.0f, -3.0f, 0.0f, 3.0f, 9.0f, 18.0f, 36.0f};
    int t = act[ACT_TURN];
    if(t < 0) t = ACT_TURN_N/2;
    if(t >= ACT_TURN_N) t = ACT_TURN_N/2;
    float bin_step = k_turn_deg[t];
    float step = bin_step;
    if(opp){
        /* Aim at predicted opponent position ~2 ticks ahead (mirrors client lead). */
        float aim_x = opp->x + opp->vx * 0.10f;
        float aim_z = opp->z + opp->vz * 0.10f;
        float fx0,fz0; yaw_to_dir(f->yaw_deg,&fx0,&fz0);
        float rx0 = fz0, rz0 = -fx0;
        float dx = aim_x - f->x, dz = aim_z - f->z;
        float dist = sqrtf(dx*dx + dz*dz);
        if(dist > 1e-4f){
            float rel_fwd = dx*fx0 + dz*fz0;
            float rel_right = dx*rx0 + dz*rz0;
            float angle_deg = atan2f(rel_right, rel_fwd) * (180.0f/3.14159265f);
            if(fabsf(angle_deg) < 1.0f) step = 0.f;
            /* Aim servo: whenever the policy is not deliberately turning away,
             * snap proportionally to the lead point up to the hardest bin --
             * the chosen bin magnitude must not throttle cursor speed (that
             * made in-game aim lag strafing targets badly). The policy turn
             * head retains control of deliberate away-turns (full bin). */
            else if(bin_step == 0.f) step = clampf(angle_deg, -TURN_DEG_PER_TICK, TURN_DEG_PER_TICK);
            else if((angle_deg > 0.f) == (bin_step > 0.f))
                step = clampf(angle_deg, -TURN_DEG_PER_TICK, TURN_DEG_PER_TICK);
            else step = bin_step;
        }
    }
    f->prev_yaw_step = f->last_yaw_step;
    f->last_yaw_step = step;
    f->yaw_deg += step;
    if(f->yaw_deg > 180.f) f->yaw_deg -= 360.f;
    if(f->yaw_deg < -180.f) f->yaw_deg += 360.f;

    float fx,fz; yaw_to_dir(f->yaw_deg,&fx,&fz);
    float rx=fz, rz=-fx; /* right */
    /* Far-range backpedal override (mirrors client): beyond striking range a
     * "back" output approaches instead of retreating forever. Without this the
     * policy exploits the arena clamp by backpedalling (0-damage draws vs pool,
     * endless retreat in open world). Close-range back/kiting preserved. */
    int eff_move = act[ACT_MOVE];
    if(opp && eff_move==0){
        float ddx = opp->x - f->x, ddz = opp->z - f->z;
        if(sqrtf(ddx*ddx + ddz*ddz) > 3.25f) eff_move = 2;
    }
    float wish_x=0.f, wish_z=0.f;
    if(eff_move==2){ wish_x+=fx; wish_z+=fz; }
    else if(eff_move==0){ wish_x-=fx; wish_z-=fz; }
    if(act[ACT_STRAFE]==2){ wish_x+=rx; wish_z+=rz; }
    else if(act[ACT_STRAFE]==0){ wish_x-=rx; wish_z-=rz; }
    float len = sqrtf(wish_x*wish_x + wish_z*wish_z);
    if(len>1e-5f){ wish_x/=len; wish_z/=len; }
    float max_spd = MAX_SPEED * ((act[ACT_SPRINT]==1 && eff_move==2) ? SPRINT_MULT : 1.0f);
    f->sprint_active = (act[ACT_SPRINT]==1 && eff_move==2) ? 1 : 0;
    float target_vx = wish_x * max_spd;
    float target_vz = wish_z * max_spd;
    float dvx = target_vx - f->vx;
    float dvz = target_vz - f->vz;
    float maxdv = ACCEL * SIM_DT;
    float dlen = sqrtf(dvx*dvx + dvz*dvz);
    if(dlen > maxdv && dlen > 1e-6f){ dvx = dvx/dlen*maxdv; dvz = dvz/dlen*maxdv; }
    f->vx += dvx; f->vz += dvz;
    if(len < 1e-5f && f->on_ground){ f->vx *= FRICTION_GROUND; f->vz *= FRICTION_GROUND; }

    if(act[ACT_JUMP]==1 && f->on_ground){ f->vy = JUMP_VEL; f->on_ground=0; }
    f->vy += GRAVITY * SIM_DT;
    f->y += f->vy * SIM_DT;
    if(f->y <= 0.f){ f->y=0.f; f->vy=0.f; f->on_ground=1; } else f->on_ground=0;

    f->x += f->vx * SIM_DT;
    f->z += f->vz * SIM_DT;
    clamp_arena(f);

    if(f->attack_cd>0) f->attack_cd--;
    if(f->hurt_time>0) f->hurt_time--;
}

static float dist2d(const Fighter *a, const Fighter *b){
    float dx=a->x-b->x, dz=a->z-b->z; return sqrtf(dx*dx+dz*dz);
}

static float facing_dot_to(const Fighter *self, const Fighter *opp){
    float dx=opp->x-self->x, dz=opp->z-self->z;
    float d=sqrtf(dx*dx+dz*dz);
    if(d<1e-5f) return 0.f;
    float fx,fz; yaw_to_dir(self->yaw_deg,&fx,&fz);
    return (dx/d)*fx + (dz/d)*fz;
}

/* Could atk hit def this tick, ignoring whether atk chose to attack?
 * Positional/cooldown readiness only (range, cone, cooldowns, hurt i-frames):
 * this is what "out of reach" means for the safe-hit reward. */
static int can_hit_now(const Fighter *atk, const Fighter *def, float dist){
    if(dist>ATTACK_RANGE || dist<1e-5f) return 0;
    if(atk->attack_cd>0 || def->hurt_time>0) return 0;
    return facing_dot_to(atk,def) >= ATTACK_MIN_FACING_DOT;
}

/* Hit-and-disengage bookkeeping for one fighter after attacks resolve.
 * Landing a hit (untouched that tick) opens a window; leaving attack range
 * before it expires pays REW_DISENGAGE_BONUS once. Taking damage, or letting
 * the window expire, cancels it. */
static void disengage_reward(Fighter *f, float dealt, float taken, float dist, float *rew){
    if(dealt>0.f){
        f->post_hit_ticks = (taken>0.f) ? 0 : REW_DISENGAGE_WINDOW_TICKS;
        return;
    }
    if(f->post_hit_ticks<=0) return;
    if(taken>0.f){ f->post_hit_ticks=0; return; }
    if(dist>ATTACK_RANGE){ *rew += REW_DISENGAGE_BONUS; f->post_hit_ticks=0; return; }
    if(--f->post_hit_ticks<0) f->post_hit_ticks=0;
}

/* Combo bookkeeping for one fighter after attacks resolve: consecutive
 * grounded (non-crit) untouched hits within the window build a chain paying
 * per level beyond the first (capped); taking damage breaks the chain.
 * Crits break the chain outright -- combo is sustained grounded pressure,
 * and crit-spamming must forfeit it (opportunity cost up to +5/hit), so
 * neither strategy dominates the other. */
static void combo_reward(Fighter *f, float dealt, float taken, int crit, float *rew){
    if(taken>0.f){ f->combo=0; f->combo_timer=0; return; }
    if(dealt>0.f && crit){ f->combo=0; f->combo_timer=0; return; } /* crits break the chain */
    if(dealt>0.f && !crit){
        f->combo = (f->combo_timer>0) ? f->combo+1 : 1;
        f->combo_timer = REW_COMBO_WINDOW_TICKS;
        if(f->combo>1){
            int lvl = f->combo-1;
            if(lvl>REW_COMBO_MAX_LEVEL) lvl=REW_COMBO_MAX_LEVEL;
            *rew += REW_COMBO_BONUS_PER_LEVEL * (float)lvl;
        }
        return;
    }
    if(f->combo_timer>0){
        if(--f->combo_timer<=0){ f->combo_timer=0; f->combo=0; }
    }
}

/* Jump-setup bookkeeping for one fighter: a takeoff in striking range facing
 * the opponent (and not sprinting) arms the setup bonus, paid only if a hit
 * lands within the window -- hopping in place without connecting earns
 * nothing. Any other takeoff is charged as wasted. */
static void jump_setup_tick(Fighter *f, int gnd_pre, float dist, float facing, float dealt, int crit, float *rew){
    if(gnd_pre && !f->on_ground){
        *rew -= REW_TAKEOFF_COST; /* every takeoff must earn its keep */
        if(!f->sprint_active && dist<=ATTACK_RANGE+REW_JUMP_RANGE_MARGIN && facing>0.5f){
            f->jump_setup_timer = REW_JUMP_SETUP_WINDOW_TICKS;
            if(dealt>0.f){
                if(crit) *rew += REW_JUMP_ATTACK_BONUS;
                else *rew -= REW_JUMP_FAIL_PENALTY;
                f->jump_setup_timer=0;
            }
        } else {
            *rew -= REW_JUMP_WASTE_PENALTY;
        }
        return;
    }
    /* Setup pays only when the connecting hit is actually a crit; a non-crit
     * connection or an expired window is charged as a failed setup. */
    if(dealt>0.f && f->jump_setup_timer>0){
        if(crit) *rew += REW_JUMP_ATTACK_BONUS; else *rew -= REW_JUMP_FAIL_PENALTY;
        f->jump_setup_timer=0;
    }
    else if(f->jump_setup_timer>0){
        if(--f->jump_setup_timer<=0){ f->jump_setup_timer=0; *rew -= REW_JUMP_FAIL_PENALTY; }
    }
}

/* Stuck-strafe bookkeeping: penalize holding one strafe direction past a
 * grace streak while engaged (in/near striking range facing opponent) --
 * one-way orbiting is predictable and exploitable. */
static void strafe_stuck_tick(Fighter *f, int act_strafe, float dist, float facing, float *rew){
    int dir = (act_strafe==0) ? -1 : (act_strafe==2 ? 1 : 0);
    if(dir!=0 && dir==f->strafe_dir) f->strafe_dir_ticks++;
    else if(dir!=0){ f->strafe_dir=dir; f->strafe_dir_ticks=1; }
    else f->strafe_dir_ticks=0;
    if(f->strafe_dir_ticks>REW_STRAFE_STUCK_TICKS && dist<=ATTACK_RANGE+1.0f && facing>0.5f) *rew -= REW_STRAFE_STUCK_PENALTY;
}

void sim_obs(const Sim *s, int who, float out[OBS_DIM]){
    const Fighter *self = (who==1)?&s->a:&s->b;
    const Fighter *opp  = (who==1)?&s->b:&s->a;
    float fx,fz; yaw_to_dir(self->yaw_deg,&fx,&fz);
    float rx=fz, rz=-fx;
    float dx = opp->x - self->x;
    float dz = opp->z - self->z;
    float dist = sqrtf(dx*dx+dz*dz);
    float rel_fwd = dx*fx + dz*fz;
    float rel_right = dx*rx + dz*rz;
    float dvx = opp->vx - self->vx;
    float dvz = opp->vz - self->vz;
    float rel_vel_fwd = dvx*fx + dvz*fz;
    float rel_vel_right = dvx*rx + dvz*rz;
    float facing_dot = 0.f;
    if(dist > 1e-5f) facing_dot = (dx/dist)*fx + (dz/dist)*fz;

    /* wall distances along local axes (ray to axis-aligned arena bounds) */
    float wall_fwd=99.f, wall_back=99.f, wall_left=99.f, wall_right=99.f;
    float dirs[4][2] = {{fx,fz},{-fx,-fz},{-rx,-rz},{rx,rz}};
    float *outs[4] = {&wall_fwd,&wall_back,&wall_left,&wall_right};
    for(int k=0;k<4;k++){
        float ddx=dirs[k][0], ddz=dirs[k][1];
        float best=99.f;
        if(fabsf(ddx)>1e-6f){ float t=((ddx>0?ARENA_HALF_SIZE:-ARENA_HALF_SIZE)-self->x)/ddx; if(t>0 && t<best) best=t; }
        if(fabsf(ddz)>1e-6f){ float t=((ddz>0?ARENA_HALF_SIZE:-ARENA_HALF_SIZE)-self->z)/ddz; if(t>0 && t<best) best=t; }
        *outs[k]=best;
    }

    out[O_REL_FWD] = clampf(rel_fwd / 10.0f, -1.f, 1.f);
    out[O_REL_RIGHT] = clampf(rel_right / 10.0f, -1.f, 1.f);
    out[O_REL_VEL_FWD] = clampf(rel_vel_fwd / 8.0f, -1.f, 1.f);
    out[O_REL_VEL_RIGHT] = clampf(rel_vel_right / 8.0f, -1.f, 1.f);
    out[O_DISTANCE] = clampf(dist / 14.0f, 0.f, 1.f);
    out[O_SELF_HP] = self->health / MAX_HEALTH;
    out[O_OPP_HP] = opp->health / MAX_HEALTH;
    out[O_SELF_CD] = (float)self->attack_cd / (float)ATTACK_COOLDOWN_TICKS;
    out[O_OPP_CD] = 0.0f; /* client cannot observe opponent cooldown; report 0 for parity */
    out[O_SELF_HURT] = (float)self->hurt_time / (float)HURT_TICKS;
    out[O_OPP_HURT] = (float)opp->hurt_time / (float)HURT_TICKS;
    out[O_SELF_GROUND] = self->on_ground ? 1.f : 0.f;
    out[O_OPP_GROUND] = opp->on_ground ? 1.f : 0.f;
    (void)wall_fwd; (void)wall_back; (void)wall_left; (void)wall_right;
    /* Client has no arena walls (open world): report "far" (1.0), matching deployment. */
    out[O_WALL_FWD] = 1.0f;
    out[O_WALL_BACK] = 1.0f;
    out[O_WALL_LEFT] = 1.0f;
    out[O_WALL_RIGHT] = 1.0f;
    out[O_FACING_DOT] = clampf(facing_dot, -1.f, 1.f);
    /* Vertical velocity (normalized): critical for timing crits (falling, vy<0)
     * and for knowing jump phase. Sprint flag: sprinting blocks crits in vanilla
     * and changes speed, so the policy must see it to avoid oblivious jump-spam. */
    out[O_SELF_VEL_Y] = clampf(self->vy / 10.0f, -1.f, 1.f);
    out[O_OPP_VEL_Y]  = clampf(opp->vy  / 10.0f, -1.f, 1.f);
    out[O_SELF_SPRINT] = self->sprint_active ? 1.f : 0.f;

    /* Observation noise: deployment obs come from interpolated remote
     * entities (velocity/position spikes every tick), while clean sim obs
     * let the policy overfit to exact values and flip turn decisions on
     * noise it never saw in training. Small gaussian noise on the noisy
     * channels trains robustness; seeded per-episode so runs stay
     * deterministic for a given seed. */
    {
        Sim *ms = (Sim *)(void *)s;
        out[O_REL_FWD]       = clampf(out[O_REL_FWD]       + randn(&ms->obs_seed)*0.02f, -1.f, 1.f);
        out[O_REL_RIGHT]     = clampf(out[O_REL_RIGHT]     + randn(&ms->obs_seed)*0.02f, -1.f, 1.f);
        out[O_REL_VEL_FWD]   = clampf(out[O_REL_VEL_FWD]   + randn(&ms->obs_seed)*0.12f, -1.f, 1.f);
        out[O_REL_VEL_RIGHT] = clampf(out[O_REL_VEL_RIGHT] + randn(&ms->obs_seed)*0.12f, -1.f, 1.f);
        out[O_DISTANCE]      = clampf(out[O_DISTANCE]      + randn(&ms->obs_seed)*0.008f, 0.f, 1.f);
        out[O_FACING_DOT]    = clampf(out[O_FACING_DOT]    + randn(&ms->obs_seed)*0.03f, -1.f, 1.f);
        out[O_SELF_VEL_Y]    = clampf(out[O_SELF_VEL_Y]    + randn(&ms->obs_seed)*0.08f, -1.f, 1.f);
        out[O_OPP_VEL_Y]     = clampf(out[O_OPP_VEL_Y]     + randn(&ms->obs_seed)*0.08f, -1.f, 1.f);
    }
}

static void try_attack(Sim *s, int who, const int act[ACT_HEADS], float *dmg_dealt, int *swung, int *crit, int *precise){
    Fighter *self = (who==1)?&s->a:&s->b;
    Fighter *opp  = (who==1)?&s->b:&s->a;
    *dmg_dealt = 0.f;
    if(swung) *swung = 0;
    if(crit) *crit = 0;
    if(precise) *precise = 0;
    if(act[ACT_ATTACK] != 1) return;
    if(self->attack_cd > 0) return;
    if(swung) *swung = 1; /* swing consumed the cooldown, hit or miss */
    self->attack_cd = ATTACK_COOLDOWN_TICKS;
    float dx = opp->x - self->x;
    float dz = opp->z - self->z;
    float dist = sqrtf(dx*dx+dz*dz);
    if(dist > ATTACK_RANGE || dist < 1e-5f) return;
    float fx,fz; yaw_to_dir(self->yaw_deg,&fx,&fz);
    float dot = (dx/dist)*fx + (dz/dist)*fz;
    if(dot < ATTACK_MIN_FACING_DOT) return; /* ~26 deg cone: closer to the client's crosshair-on-hitbox requirement than the old ~45 deg; the aim-assist execution makes this precision achievable */
    if(opp->hurt_time > 0) return;
    /* Crit: hit while falling (airborne, vy < 0) and NOT sprinting, mirroring
     * vanilla crit conditions -- the client gets these for free from real jump
     * physics and crosshair attacks, so the sim pays the same way. Sprinting
     * blocks crits in vanilla; without this check the policy learns to
     * sprint-jump-attack and then never crits in game. */
    int is_crit = (!self->on_ground && self->vy < 0.f && !self->sprint_active) ? 1 : 0;
    float dmg = ATTACK_DAMAGE * (is_crit ? ATTACK_CRIT_MULT : 1.0f);
    opp->health -= dmg;
    if(opp->health < 0.f) opp->health = 0.f;
    opp->hurt_time = HURT_TICKS;
    opp->vx += (dx/dist) * KNOCKBACK * 10.0f;
    opp->vz += (dz/dist) * KNOCKBACK * 10.0f;
    *dmg_dealt = dmg;
    if(crit) *crit = is_crit;
    if(precise) *precise = (dot >= PRECISE_HIT_DOT) ? 1 : 0;
}

void sim_step(Sim *s, const int act_a[ACT_HEADS], const int act_b[ACT_HEADS], float *rew_a, float *rew_b){
    if(s->done){ *rew_a=0; *rew_b=0; return; }
    float prev_dist = dist2d(&s->a, &s->b);
    int a_gnd_pre = s->a.on_ground, b_gnd_pre = s->b.on_ground;
    fighter_step(&s->a, &s->b, act_a);
    fighter_step(&s->b, &s->a, act_b);
    /* Combat geometry just before attacks resolve (positions do not change
     * during attacks): retaliation readiness + hurt i-frames, captured for
     * both fighters up front so the safe-hit reward is order-independent. */
    float dist_now = dist2d(&s->a, &s->b);
    int a_hurt_pre = s->a.hurt_time, b_hurt_pre = s->b.hurt_time;
    int a_cd_now = s->a.attack_cd, b_cd_now = s->b.attack_cd;
    int a_can_hit_b = can_hit_now(&s->a, &s->b, dist_now);
    int b_can_hit_a = can_hit_now(&s->b, &s->a, dist_now);
    float dmg_a=0.f, dmg_b=0.f;
    int swung_a=0, swung_b=0, crit_a=0, crit_b=0, prec_a=0, prec_b=0;
    try_attack(s, 1, act_a, &dmg_a, &swung_a, &crit_a, &prec_a);
    try_attack(s, 2, act_b, &dmg_b, &swung_b, &crit_b, &prec_b);
    s->a.dmg_taken_total += dmg_b;
    s->b.dmg_taken_total += dmg_a;

    float ra = 0.f, rb = 0.f;
    ra += dmg_a * REW_DAMAGE_DEALT;
    ra += dmg_b * REW_DAMAGE_TAKEN;
    rb += dmg_b * REW_DAMAGE_DEALT;
    rb += dmg_a * REW_DAMAGE_TAKEN;
    ra += REW_TIME_PENALTY;
    rb += REW_TIME_PENALTY;
    /* Staying out of striking range bleeds: closing distance is always worth
     * something, so passivity at range is never free. */
    if(dist_now>ATTACK_RANGE){ ra -= REW_RANGE_PENALTY; rb -= REW_RANGE_PENALTY; }
    /* Sprinting while actually closing distance pays (gated on closing so
     * orbiting/circling can't farm it). Applies at any range so the policy
     * learns to sprint-approach and pressure, not just walk. */
    if(s->a.sprint_active && (prev_dist-dist_now)>0.05f) ra += REW_SPRINT_CLOSE_BONUS;
    if(s->b.sprint_active && (prev_dist-dist_now)>0.05f) rb += REW_SPRINT_CLOSE_BONUS;

    /* Landing a hit: flat bonus per hit, on top of the per-damage reward. */
    if(dmg_a>0.f) ra += REW_HIT_BONUS;
    if(dmg_b>0.f) rb += REW_HIT_BONUS;
    /* Crits pay extra on top of their multiplied damage. */
    if(dmg_a>0.f && crit_a) ra += REW_CRIT_BONUS;
    if(dmg_b>0.f && crit_b) rb += REW_CRIT_BONUS;
    /* Precise hits (crosshair-grade alignment) pay a small bonus. */
    if(dmg_a>0.f && prec_a) ra += REW_PRECISE_HIT_BONUS;
    if(dmg_b>0.f && prec_b) rb += REW_PRECISE_HIT_BONUS;
    /* Whiffed swings cost the attacker (aim + spacing discipline). */
    if(swung_a && dmg_a<=0.f) ra -= REW_WHiff_PENALTY;
    if(swung_b && dmg_b<=0.f) rb -= REW_WHiff_PENALTY;
    /* Attack pressed while still on cooldown is wasted: penalize per press
     * so the policy learns to strike only when ready (spacing). */
    if(act_a[ACT_ATTACK]==1 && a_cd_now>0){ ra -= REW_EARLY_PRESS_PENALTY; s->a.pressed_early=1; }
    if(act_b[ACT_ATTACK]==1 && b_cd_now>0){ rb -= REW_EARLY_PRESS_PENALTY; s->b.pressed_early=1; }
    /* Patient strike: hit landed with no early presses since the last swing. */
    if(swung_a){
        if(dmg_a>0.f && s->a.has_swung && !s->a.pressed_early) ra += REW_PATIENT_HIT_BONUS;
        s->a.pressed_early=0; s->a.has_swung=1;
    }
    if(swung_b){
        if(dmg_b>0.f && s->b.has_swung && !s->b.pressed_early) rb += REW_PATIENT_HIT_BONUS;
        s->b.pressed_early=0; s->b.has_swung=1;
    }
    /* Waiting ready: on cooldown, in striking range facing the opponent,
     * and not pressing attack -- holding spacing until the hit is due. */
    if(a_cd_now>0 && act_a[ACT_ATTACK]!=1 && dist_now<=ATTACK_RANGE && facing_dot_to(&s->a,&s->b)>=ATTACK_MIN_FACING_DOT) ra += REW_WAIT_READY_BONUS;
    if(b_cd_now>0 && act_b[ACT_ATTACK]!=1 && dist_now<=ATTACK_RANGE && facing_dot_to(&s->b,&s->a)>=ATTACK_MIN_FACING_DOT) rb += REW_WAIT_READY_BONUS;
    /* Crit setup: takeoff arms a bonus paid only when a hit lands shortly
     * after (see jump_setup_tick); wasted takeoffs are charged instead. */
    jump_setup_tick(&s->a, a_gnd_pre, dist_now, facing_dot_to(&s->a,&s->b), dmg_a, crit_a, &ra);
    jump_setup_tick(&s->b, b_gnd_pre, dist_now, facing_dot_to(&s->b,&s->a), dmg_b, crit_b, &rb);
    /* Aim jitter: penalize yaw-step changes. Steady tracking costs ~0 while
     * rapid direction flips (jittery aim) cost per flip. */
    ra -= REW_TURN_JITTER_SCALE * clampf(fabsf(s->a.last_yaw_step - s->a.prev_yaw_step)/TURN_DEG_PER_TICK, 0.f, 1.f);
    rb -= REW_TURN_JITTER_SCALE * clampf(fabsf(s->b.last_yaw_step - s->b.prev_yaw_step)/TURN_DEG_PER_TICK, 0.f, 1.f);
    strafe_stuck_tick(&s->a, act_a[ACT_STRAFE], dist_now, facing_dot_to(&s->a,&s->b), &ra);
    strafe_stuck_tick(&s->b, act_b[ACT_STRAFE], dist_now, facing_dot_to(&s->b,&s->a), &rb);
    /* Hitting while the opponent is out of reach: they could not hit back
     * this tick (on cooldown, facing away, or attacker in hurt i-frames). */
    if(dmg_a>0.f && !b_can_hit_a) ra += REW_SAFE_HIT_BONUS;
    if(dmg_b>0.f && !a_can_hit_b) rb += REW_SAFE_HIT_BONUS;
    /* Not getting hit: opponent swung and missed at near-striking range while
     * the defender was vulnerable (not in i-frames). Range-gated so staying
     * far away cannot farm it. */
    if(swung_b && dmg_b<=0.f && a_hurt_pre<=0 && dist_now<=ATTACK_RANGE+REW_DODGE_RANGE_MARGIN && (s->a.post_hit_ticks>0 || dmg_a>0.f)) ra += REW_DODGE_BONUS;
    if(swung_a && dmg_a<=0.f && b_hurt_pre<=0 && dist_now<=ATTACK_RANGE+REW_DODGE_RANGE_MARGIN && (s->b.post_hit_ticks>0 || dmg_b>0.f)) rb += REW_DODGE_BONUS;
    /* S-tap / spacing: after landing a hit, briefly backing off (move back) to
     * create distance is rewarded -- this teaches spacing/knockback control
     * instead of face-tanking. Disengage bonus pays when range is actually broken. */
    if(s->a.post_hit_ticks>0 && act_a[ACT_MOVE]==0 && (dist_now - prev_dist) > 0.005f) ra += 0.06f;
    if(s->b.post_hit_ticks>0 && act_b[ACT_MOVE]==0 && (dist_now - prev_dist) > 0.005f) rb += 0.06f;
    /* Hit-and-disengage: leave opponent range untouched shortly after a hit. */
    disengage_reward(&s->a, dmg_a, dmg_b, dist_now, &ra);
    disengage_reward(&s->b, dmg_b, dmg_a, dist_now, &rb);
    /* Combo chains: consecutive grounded untouched hits pay escalating bonuses. */
    combo_reward(&s->a, dmg_a, dmg_b, crit_a, &ra);
    combo_reward(&s->b, dmg_b, dmg_a, crit_b, &rb);

    {
        float new_dist = dist_now;
        float delta = prev_dist - new_dist; /* positive when closer */
        /* Approach shaping: the aim bonus fades with aim_dist_scale, but the
         * base approach term never fades -- closing distance always pays. */
        {
            float app = REW_APPROACH_SCALE + s->aim_dist_scale;
            ra += clampf(delta, -0.2f, 0.2f) * app;
            rb += clampf(-delta, -0.2f, 0.2f) * app;
        }
        /* Facing shaping: reward looking at opponent (small). */
        float ax=s->b.x-s->a.x, az=s->b.z-s->a.z; float da=sqrtf(ax*ax+az*az);
        float bx=s->a.x-s->b.x, bz=s->a.z-s->b.z; float db=sqrtf(bx*bx+bz*bz);
        if(da>1e-5f && db>1e-5f){
            float afx,afz,bfx,bfz; yaw_to_dir(s->a.yaw_deg,&afx,&afz); yaw_to_dir(s->b.yaw_deg,&bfx,&bfz);
            float adot = (ax/da)*afx + (az/da)*afz;
            float bdot = (bx/db)*bfx + (bz/db)*bfz;
            /* Precise aim pays: cubic in facing dot (steady alignment >> swinging
             * through it), and only in striking range (no far-face farming). */
            if(da<=ATTACK_RANGE) ra += adot*adot*adot * REW_FACING_SCALE;
            if(db<=ATTACK_RANGE) rb += bdot*bdot*bdot * REW_FACING_SCALE;
            /* Penalize spinning in place while far away (center turn bin = no turn) */
            if(da > 4.0f && act_a[ACT_TURN] != ACT_TURN_N/2 && fabsf(adot) < 0.3f) ra -= 0.005f;
            if(db > 4.0f && act_b[ACT_TURN] != ACT_TURN_N/2 && fabsf(bdot) < 0.3f) rb -= 0.005f;
        }
    }

    s->tick++;
    if(s->a.health <= 0.f || s->b.health <= 0.f || s->tick >= MAX_TICKS){
        s->done = 1;
        if(s->b.health <= 0.f && s->a.health > 0.f){
            s->winner=1; ra += REW_WIN; rb += REW_LOSE;
            /* Winning while healthy pays more; a flawless (untouched) win pays most. */
            ra += REW_WIN_HEALTH_BONUS_MAX * (s->a.health / MAX_HEALTH);
            if(s->a.dmg_taken_total <= 0.f) ra += REW_FLAWLESS_WIN_BONUS;
        }
        else if(s->a.health <= 0.f && s->b.health > 0.f){
            s->winner=2; rb += REW_WIN; ra += REW_LOSE;
            rb += REW_WIN_HEALTH_BONUS_MAX * (s->b.health / MAX_HEALTH);
            if(s->b.dmg_taken_total <= 0.f) rb += REW_FLAWLESS_WIN_BONUS;
        }
        else {
            if(s->a.health > s->b.health) { s->winner=1; ra += REW_WIN*0.25f; rb += REW_LOSE*0.25f; }
            else if(s->b.health > s->a.health) { s->winner=2; rb += REW_WIN*0.25f; ra += REW_LOSE*0.25f; }
            else { s->winner=0; }
        }
    }
    *rew_a = ra; *rew_b = rb;
}

void scripted_action(const Sim *s, int who, int out[ACT_HEADS]){
    for(int i=0;i<ACT_HEADS;i++) out[i]=0;
    out[ACT_MOVE]=1; out[ACT_STRAFE]=1; out[ACT_TURN]=ACT_TURN_N/2; /* defaults: no turn */
    const Fighter *self = (who==1)?&s->a:&s->b;
    const Fighter *opp  = (who==1)?&s->b:&s->a;
    float dx = opp->x - self->x;
    float dz = opp->z - self->z;
    float dist = sqrtf(dx*dx+dz*dz);
    float fx,fz; yaw_to_dir(self->yaw_deg,&fx,&fz);
    float rx=fz, rz=-fx;
    float dot = 0.f; if(dist>1e-5f) dot = (dx/dist)*fx + (dz/dist)*fz;
    /* turn toward target with magnitude, 9 bins centered at ACT_TURN_N/2 */
    float right_dot = (dist>1e-5f)? (dx/dist)*rx + (dz/dist)*rz : 0.f;
    int tc = ACT_TURN_N/2;
    if(right_dot > 0.60f) out[ACT_TURN]=tc+4;
    else if(right_dot > 0.35f) out[ACT_TURN]=tc+3;
    else if(right_dot > 0.15f) out[ACT_TURN]=tc+2;
    else if(right_dot > 0.03f) out[ACT_TURN]=tc+1;
    else if(right_dot < -0.60f) out[ACT_TURN]=tc-4;
    else if(right_dot < -0.35f) out[ACT_TURN]=tc-3;
    else if(right_dot < -0.15f) out[ACT_TURN]=tc-2;
    else if(right_dot < -0.03f) out[ACT_TURN]=tc-1;
    else out[ACT_TURN]=tc;

    /* move: hold a spacing band (~2.7-3.2) like a player controlling range --
     * rush in from far, ease off when the opponent is at touching distance */
    if(dist > 4.5f) { out[ACT_MOVE]=2; out[ACT_SPRINT]=1; }
    else if(dist > 3.2f) { out[ACT_MOVE]=2; out[ACT_SPRINT]=0; }
    else if(dist < 2.7f) { out[ACT_MOVE]=0; out[ACT_SPRINT]=0; }
    else { out[ACT_MOVE]=1; out[ACT_SPRINT]=0; }

    /* strafe circle */
    out[ACT_STRAFE] = ((s->tick / 20) % 2 == 0) ? 2 : 0;

    /* jump occasionally */
    out[ACT_JUMP] = (s->tick % 40 == 0) ? 1 : 0;

    /* attack when facing and in range */
    if(dist <= ATTACK_RANGE && dot > ATTACK_MIN_FACING_DOT && self->attack_cd == 0) out[ACT_ATTACK]=1;
    else out[ACT_ATTACK]=0;
}
