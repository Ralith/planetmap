use criterion::{criterion_group, criterion_main, Criterion};
#[cfg(feature = "parry")]
use parry3d_f64::{
    math::{Pose, Vector},
    query::{
        ContactManifold, NonlinearRigidMotion, PersistentQueryDispatcher, PointQuery,
        QueryDispatcher, Ray, RayCast, ShapeCastOptions,
    },
    shape::Ball,
};

#[cfg(feature = "parry")]
use planetmap::parry::{FlatTerrain, Planet, PlanetDispatcher};
use planetmap::*;

#[cfg(feature = "parry")]
criterion_group!(benches, cache, face_coords, collision);
#[cfg(not(feature = "parry"))]
criterion_group!(benches, cache, face_coords);
criterion_main!(benches);

fn face_coords(c: &mut Criterion) {
    c.bench_function("get vector coordinates on face", |b| {
        b.iter(|| {
            let v = na::Vector3::new(0.42, 0.17, 0.12);
            std::hint::black_box(cubemap::Face::coords(&v));
        });
    });
}

fn cache(c: &mut Criterion) {
    use planetmap::cache::{
        slots_needed, Lod, SphericalCap, View, ViewParams, MIN_UNIT_DELTA_SPLIT_FACTOR,
    };

    let z_view = ViewParams {
        max_depth: 12,
        lod: Some(Lod {
            origin: na::Point3::from(na::Vector3::z()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        }),
        bounds: None,
    };
    let mut mgr = CacheManager::new(2048, Default::default());
    let mut view = View::with_capacity(2048);
    let mut transfers = Vec::with_capacity(2048);
    mgr.update(&mut transfers).view(&mut view, z_view);
    resolve_transfers(&mut mgr, &mut transfers);
    c.bench_function("best-case update", move |b| {
        let mut transfers = Vec::with_capacity(2048);
        b.iter(|| mgr.update(&mut transfers).view(&mut view, z_view));
        transfers.clear();
    });

    let mut mgr = CacheManager::new(2048, Default::default());
    let mut view = View::with_capacity(2048);
    mgr.update(&mut transfers).view(&mut view, z_view);
    resolve_transfers(&mut mgr, &mut transfers);
    let diagonal1 = ViewParams {
        max_depth: 12,
        lod: Some(Lod {
            origin: na::Point3::from(-na::Vector3::new(1.0, 1.0, 1.0).normalize()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        }),
        bounds: None,
    };
    let diagonal2 = ViewParams {
        max_depth: 12,
        lod: Some(Lod {
            origin: na::Point3::from(na::Vector3::new(1.0, 1.0, 1.0).normalize()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        }),
        bounds: None,
    };
    c.bench_function("worst-case update", move |b| {
        let mut which = true;
        b.iter(|| {
            if which {
                mgr.update(&mut transfers).view(&mut view, diagonal1);
            } else {
                mgr.update(&mut transfers).view(&mut view, diagonal2);
            }
            resolve_transfers(&mut mgr, &mut transfers);
            which = !which;
        });
        transfers.clear();
    });

    let cap_depth = 6;
    let cap1 = ViewParams {
        max_depth: cap_depth,
        lod: None,
        bounds: Some(SphericalCap {
            direction: na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0)),
            half_angle: 0.25,
        }),
    };
    let cap2 = ViewParams {
        max_depth: cap_depth,
        lod: None,
        bounds: Some(SphericalCap {
            direction: na::Unit::new_normalize(-na::Vector3::new(1.0, 1.0, 1.0)),
            half_angle: 0.25,
        }),
    };
    let cap_slots = slots_needed(cap_depth, None, Some(0.25));
    let mut mgr = CacheManager::new(cap_slots, Default::default());
    let mut view = View::with_capacity(cap_slots);
    let mut transfers = Vec::with_capacity(cap_slots);
    mgr.update(&mut transfers).view(&mut view, cap1);
    resolve_transfers(&mut mgr, &mut transfers);
    c.bench_function("spherical cap best-case update", move |b| {
        let mut transfers = Vec::with_capacity(cap_slots);
        b.iter(|| mgr.update(&mut transfers).view(&mut view, cap1));
        transfers.clear();
    });

    let mut mgr = CacheManager::new(cap_slots, Default::default());
    let mut view = View::with_capacity(cap_slots);
    let mut transfers = Vec::with_capacity(cap_slots);
    mgr.update(&mut transfers).view(&mut view, cap1);
    resolve_transfers(&mut mgr, &mut transfers);
    c.bench_function("spherical cap worst-case update", move |b| {
        let mut which = true;
        b.iter(|| {
            if which {
                mgr.update(&mut transfers).view(&mut view, cap1);
            } else {
                mgr.update(&mut transfers).view(&mut view, cap2);
            }
            resolve_transfers(&mut mgr, &mut transfers);
            which = !which;
        });
        transfers.clear();
    });

    const EARTH_RADIUS: f64 = 6_371e3;
    let half_angle = 50e3 / EARTH_RADIUS;
    let dir = na::Unit::new_normalize(na::Vector3::new(1.0, 1.0, 1.0));
    let perspective_depth = 12;
    let cap_depth = 10;
    let perspective = ViewParams {
        max_depth: perspective_depth,
        lod: Some(Lod {
            origin: na::Point3::from(dir.into_inner()),
            split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
        }),
        bounds: None,
    };
    let cap = ViewParams {
        max_depth: cap_depth,
        lod: None,
        bounds: Some(SphericalCap {
            direction: dir,
            half_angle,
        }),
    };
    let slots = slots_needed(perspective_depth, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None)
        + slots_needed(cap_depth, None, Some(half_angle));
    let mut mgr = CacheManager::new(slots, Default::default());
    let mut main_view = View::with_capacity(slots);
    let mut cap_view = View::with_capacity(slots);
    let mut transfers = Vec::with_capacity(slots);
    {
        let mut update = mgr.update(&mut transfers);
        update.view(&mut main_view, perspective);
        update.view(&mut cap_view, cap);
    }
    resolve_transfers(&mut mgr, &mut transfers);
    c.bench_function("perspective + 50km cap update", move |b| {
        let mut transfers = Vec::with_capacity(slots);
        b.iter(|| {
            let mut update = mgr.update(&mut transfers);
            update.view(&mut main_view, perspective);
            update.view(&mut cap_view, cap);
        });
        transfers.clear();
    });

    // Cycle across 4 orthogonal viewpoints in a 1.5x-sized cache so every update triggers partial
    // LRU eviction and reallocation.
    let evict_depth = 12;
    let evict_slots = slots_needed(evict_depth, Some(MIN_UNIT_DELTA_SPLIT_FACTOR), None) * 3 / 2;
    let mut mgr = CacheManager::new(evict_slots, Default::default());
    let mut view = View::with_capacity(evict_slots);
    let mut transfers = Vec::with_capacity(evict_slots);
    let views = [
        ViewParams {
            max_depth: evict_depth,
            lod: Some(Lod {
                origin: na::Point3::from(na::Vector3::x()),
                split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
            }),
            bounds: None,
        },
        ViewParams {
            max_depth: evict_depth,
            lod: Some(Lod {
                origin: na::Point3::from(na::Vector3::y()),
                split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
            }),
            bounds: None,
        },
        ViewParams {
            max_depth: evict_depth,
            lod: Some(Lod {
                origin: na::Point3::from(-na::Vector3::x()),
                split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
            }),
            bounds: None,
        },
        ViewParams {
            max_depth: evict_depth,
            lod: Some(Lod {
                origin: na::Point3::from(-na::Vector3::y()),
                split_factor: MIN_UNIT_DELTA_SPLIT_FACTOR,
            }),
            bounds: None,
        },
    ];
    for &v in &views[..2] {
        mgr.update(&mut transfers).view(&mut view, v);
        resolve_transfers(&mut mgr, &mut transfers);
    }
    c.bench_function("evicting update", move |b| {
        let mut i = 0usize;
        b.iter(|| {
            mgr.update(&mut transfers).view(&mut view, views[i & 3]);
            resolve_transfers(&mut mgr, &mut transfers);
            i += 1;
        });
        transfers.clear();
    });
}

fn resolve_transfers(mgr: &mut CacheManager, transfers: &mut Vec<Chunk>) {
    for &mut transfer in transfers {
        let slot = mgr.allocate(transfer).unwrap();
        mgr.release(slot);
    }
}

#[cfg(feature = "parry")]
fn collision(c: &mut Criterion) {
    use std::sync::Arc;

    const PLANET_RADIUS: f64 = 6371e3;
    let ball = Ball { radius: 1.0 };
    let planet = Planet::new(
        Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
        32,
        PLANET_RADIUS,
    );

    c.bench_function("intersect", |b| {
        b.iter(|| {
            assert!(
                PlanetDispatcher
                    .intersection_test(&Pose::translation(PLANET_RADIUS, 0.0, 0.0), &planet, &ball,)
                    .unwrap()
                    .intersecting
            );
        });
    });

    c.bench_function("short raycast", |b| {
        b.iter(|| {
            planet.cast_local_ray(
                &Ray {
                    origin: Vector::new(PLANET_RADIUS + 1.0, 0.0, 0.0),
                    dir: Vector::Y,
                },
                1e1,
                true,
            );
        });
    });

    c.bench_function("long raycast", |b| {
        b.iter(|| {
            planet.cast_local_ray(
                &Ray {
                    origin: Vector::new(PLANET_RADIUS + 1.0, 0.0, 0.0),
                    dir: Vector::Y,
                },
                1e3,
                true,
            );
        });
    });

    c.bench_function("project point", |b| {
        b.iter(|| {
            planet.project_point(
                &Pose::identity(),
                Vector::new(PLANET_RADIUS + 1.0, 0.0, 0.0),
                true,
            )
        });
    });

    let large_ball = Ball { radius: 500.0 };
    c.bench_function("contact manifolds", |b| {
        let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
        let mut workspace = None;
        let pos = Pose::translation(PLANET_RADIUS + 499.0, 500.0, 500.0);
        b.iter(|| {
            PlanetDispatcher
                .contact_manifolds(
                    &pos,
                    &planet,
                    &large_ball,
                    0.0,
                    &mut manifolds,
                    &mut workspace,
                )
                .unwrap();
            std::hint::black_box(manifolds.len());
        });
    });

    c.bench_function("contact manifolds high altitude", |b| {
        let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
        let mut workspace = None;
        let pos = Pose::translation(PLANET_RADIUS + 1000.0, 500.0, 500.0);
        b.iter(|| {
            PlanetDispatcher
                .contact_manifolds(&pos, &planet, &ball, 0.0, &mut manifolds, &mut workspace)
                .unwrap();
            std::hint::black_box(manifolds.len());
        });
    });

    let shared_planet = Arc::new(Planet::new(
        Arc::new(FlatTerrain::new(2u32.pow(12), 17)),
        32,
        PLANET_RADIUS,
    ));
    c.bench_function("contact manifolds parallel", |b| {
        b.iter(|| {
            std::thread::scope(|s| {
                for i in 0..4 {
                    let planet = &shared_planet;
                    s.spawn(move || {
                        let mut manifolds = Vec::<ContactManifold<(), ()>>::new();
                        let mut workspace = None;
                        let offset = 200.0 * i as f64;
                        let pos = Pose::translation(PLANET_RADIUS + 499.0, offset, offset);
                        for _ in 0..16 {
                            PlanetDispatcher
                                .contact_manifolds(
                                    &pos,
                                    planet.as_ref(),
                                    &large_ball,
                                    0.0,
                                    &mut manifolds,
                                    &mut workspace,
                                )
                                .unwrap();
                        }
                        std::hint::black_box(manifolds.len());
                    });
                }
            });
        });
    });

    let cast_ball = Ball { radius: 200.0 };
    c.bench_function("cast shapes", |b| {
        let pos = Pose::translation(PLANET_RADIUS + 600.0, 500.0, 500.0);
        let vel = Vector::new(-1.0, 0.0, 0.0);
        let options = ShapeCastOptions {
            max_time_of_impact: 2000.0,
            stop_at_penetration: false,
            ..Default::default()
        };
        b.iter(|| {
            std::hint::black_box(
                PlanetDispatcher
                    .cast_shapes(&pos, vel, &planet, &cast_ball, options)
                    .unwrap(),
            );
        });
    });

    c.bench_function("cast shapes glancing", |b| {
        let pos = Pose::translation(PLANET_RADIUS + 400.0, 500.0, 500.0);
        let vel = Vector::new(-0.25, 1.0, 1.0).normalize();
        let options = ShapeCastOptions {
            max_time_of_impact: 3000.0,
            stop_at_penetration: false,
            ..Default::default()
        };
        b.iter(|| {
            std::hint::black_box(
                PlanetDispatcher
                    .cast_shapes(&pos, vel, &planet, &cast_ball, options)
                    .unwrap(),
            );
        });
    });

    c.bench_function("cast shapes long diagonal", |b| {
        let small_ball = Ball { radius: 20.0 };
        let pos = Pose::translation(PLANET_RADIUS + 800.0, 500.0, 500.0);
        let vel = Vector::new(-0.1, 1.0, 1.0).normalize();
        let options = ShapeCastOptions {
            max_time_of_impact: 12_000.0,
            stop_at_penetration: false,
            ..Default::default()
        };
        b.iter(|| {
            std::hint::black_box(
                PlanetDispatcher
                    .cast_shapes(&pos, vel, &planet, &small_ball, options)
                    .unwrap(),
            );
        });
    });

    c.bench_function("cast shapes nonlinear", |b| {
        let nl_ball = Ball { radius: 2.0 };
        let motion_planet = NonlinearRigidMotion::constant_position(Pose::identity());
        let motion_ball = NonlinearRigidMotion {
            start: Pose::translation(PLANET_RADIUS + 4.0, 500.0, 500.0),
            local_center: Vector::ZERO,
            linvel: Vector::new(-0.25, 1.0, 0.0).normalize() * 10.0,
            angvel: Vector::new(0.0, 0.0, 0.1),
        };
        b.iter(|| {
            std::hint::black_box(
                PlanetDispatcher
                    .cast_shapes_nonlinear(
                        &motion_planet,
                        &planet,
                        &motion_ball,
                        &nl_ball,
                        0.0,
                        5.0,
                        true,
                    )
                    .unwrap(),
            );
        });
    });

    c.bench_function("long raycast high", |b| {
        let ray = Ray {
            origin: Vector::new(PLANET_RADIUS + 100.0, 0.0, 0.0),
            dir: Vector::Y,
        };
        b.iter(|| {
            std::hint::black_box(planet.cast_local_ray(&ray, 1e4, true));
        });
    });

    let churn_planet = Planet::new(
        Arc::new(FlatTerrain::new(2u32.pow(12), 33)),
        2,
        PLANET_RADIUS,
    );
    let churn_points = [
        Vector::new(PLANET_RADIUS, 0.0, 0.0),
        Vector::new(-PLANET_RADIUS, 0.0, 0.0),
        Vector::new(0.0, PLANET_RADIUS, 0.0),
        Vector::new(0.0, -PLANET_RADIUS, 0.0),
    ];
    c.bench_function("cache churn", |b| {
        let mut i = 0usize;
        b.iter(|| {
            let p = churn_points[i & 3];
            i += 1;
            std::hint::black_box(churn_planet.project_local_point(p, false));
        });
    });
}
