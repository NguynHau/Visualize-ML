use super::*;
use crate::{data::*, field::View, metrics::{self, LossKind}, project::*, rng::Rng};

const ROUNDS: Option<Rounds> = Some(Rounds { max: 6, first_tol: 1e-2, last_tol: 1e-6 });
const TOL: f64 = 1e-8;

const VIEW: View = View { x0: -5.0, x1: 5.0, y0: -3.5, y1: 3.5 };

fn plane(shape: Shape, n: usize, noise: f64) -> Arc<Plane> {
    let ds = synthetic(shape, [n, n], 2, noise, 11);
    let (rows, y) = select(&ds, Some(0), 1);
    let t = split(&y, 0.3, 5);
    let p = project(&ds, &rows, &t, Method::Identity, false, [0, 1]).p;
    Arc::new(Plane::new(p, y, &t))
}

fn run(spec: Spec, d: &Arc<Plane>, epochs: usize) -> Box<dyn Classifier> {
    let mut m = build(spec, d.clone());
    for _ in 0..epochs {
        if m.step() {
            break;
        }
    }
    m
}

fn acc(m: &dyn Classifier, d: &Plane) -> (f64, f64) {
    (accuracy(m.scores(), d, &d.train), accuracy(m.scores(), d, &d.test))
}

fn all_specs() -> Vec<Spec> {
    let mut v: Vec<Spec> = [
        Kernel::Linear,
        Kernel::Rbf { gamma: 0.5 },
        Kernel::Poly { degree: 4 },
        Kernel::Sigmoid,
    ]
    .map(|kernel| Spec::Svm { kernel, lambda: 0.01, lr: 0.1 })
    .to_vec();
    v.extend([
        Spec::Robust { c: 0.05, t: 0.1, tol: 1e-6, rounds: None },
        Spec::Robust { c: 0.05, t: 0.1, tol: TOL, rounds: ROUNDS },
        Spec::Logistic { lambda: 0.01, lr: 0.1 },
        Spec::Perceptron { lr: 0.1, seed: 1 },
        Spec::Knn { k: 5, metric: Metric::Euclidean },
        Spec::Tree { depth: 5, min_split: 2 },
        Spec::Bayes { smoothing: 1e-9 },
        Spec::Lda { shrinkage: 0.0 },
    ]);
    v
}

#[test]
fn every_model_solves_separated_blobs() {
    let d = plane(Shape::Gaussian, 100, 0.1);
    for spec in all_specs() {
        let m = run(spec, &d, 500);
        let (a, b) = acc(&*m, &d);
        assert!(a > 0.97 && b > 0.95, "{spec:?}: {a} {b}");
    }
}

#[test]
fn nonlinear_models_solve_circles_and_linear_ones_do_not() {
    let d = plane(Shape::Circles, 120, 0.1);
    for spec in [
        Spec::Svm { kernel: Kernel::Rbf { gamma: 0.5 }, lambda: 0.01, lr: 0.5 },
        Spec::Svm { kernel: Kernel::Poly { degree: 2 }, lambda: 0.01, lr: 0.5 },
        Spec::Knn { k: 5, metric: Metric::Manhattan },
        Spec::Tree { depth: 6, min_split: 2 },
        Spec::Bayes { smoothing: 1e-9 },
    ] {
        let (_, b) = acc(&*run(spec, &d, 1000), &d);
        assert!(b > 0.9, "{spec:?}: {b}");
    }
    let (a, _) = acc(&*run(Spec::Lda { shrinkage: 0.0 }, &d, 1), &d);
    assert!(a < 0.75);
}

#[test]
fn tree_solves_xor() {
    let d = plane(Shape::Xor, 100, 0.0);
    let (_, b) = acc(&*run(Spec::Tree { depth: 5, min_split: 2 }, &d, 1), &d);
    assert!(b > 0.9, "{b}");
}

#[test]
fn stored_scores_and_grid_match_direct_evaluation() {
    let d = plane(Shape::Moons, 80, 0.2);
    for spec in all_specs() {
        let mut m = run(spec, &d, 150);
        for (i, &p) in d.p.iter().enumerate() {
            let (a, b) = (m.scores()[i], m.score(p));
            assert!((a - b).abs() < 2e-3 * (1.0 + a.abs()), "{spec:?} điểm {i}: {a} {b}");
        }
        let (w, h) = m.resolution();
        let g = Grid { w, h, view: View { x0: -5.0, x1: 5.0, y0: -3.5, y1: 3.5 } };
        let mut row = vec![0.0; w];
        for j in [0, h / 2, h - 1] {
            m.fill_row(&g, j, &mut row);
            for i in (0..w).step_by(7) {
                let s = m.score([g.x(i), g.y(j)]);
                assert!((row[i] as f64 - s).abs() < 2e-3 * (1.0 + s.abs()), "{spec:?} ô {i},{j}: {} {s}", row[i]);
            }
        }
    }
}

#[test]
fn extreme_hyperparameters_stay_finite() {
    let d = plane(Shape::Overlap, 60, 1.0);
    for kernel in [Kernel::Linear, Kernel::Rbf { gamma: 5.0 }, Kernel::Poly { degree: 4 }, Kernel::Sigmoid] {
        let m = run(Spec::Svm { kernel, lambda: 10.0, lr: 1.0 }, &d, 3000);
        assert!(m.scores().iter().all(|s| s.is_finite() && s.abs() < 1e3), "{kernel:?}");
    }
    let m = run(Spec::Logistic { lambda: 10.0, lr: 1.0 }, &d, 3000);
    assert!(m.scores().iter().all(|s| s.abs() < 1e3));
}

#[test]
fn logistic_reaches_the_optimum() {
    // Ở điểm tối ưu, gradient của log loss + λ/2‖w‖² bằng 0.
    let d = plane(Shape::Overlap, 200, 0.3);
    let lambda = 0.05;
    let m = run(Spec::Logistic { lambda, lr: 1.0 }, &d, 20_000);
    let b = m.score([0.0, 0.0]);
    let w = [m.score([1.0, 0.0]) - b, m.score([0.0, 1.0]) - b];
    let mut g = [lambda * w[0], lambda * w[1], 0.0];
    for &i in &d.train {
        let e = (metrics::sigmoid(m.scores()[i]) - d.y[i] as f64) / d.train.len() as f64;
        g[0] += e * d.p[i][0];
        g[1] += e * d.p[i][1];
        g[2] += e;
    }
    assert!(g.iter().all(|v| v.abs() < 1e-4), "{g:?}");
}

#[test]
fn linear_svm_lowers_its_objective() {
    let d = plane(Shape::Overlap, 200, 0.3);
    let m = run(Spec::Svm { kernel: Kernel::Linear, lambda: 0.01, lr: 0.1 }, &d, 2000);
    let objective = |w: [f64; 2], b: f64| {
        let h: f64 = d
            .train
            .iter()
            .map(|&i| (1.0 - d.sign(i) * (w[0] * d.p[i][0] + w[1] * d.p[i][1] + b)).max(0.0))
            .sum();
        h / d.train.len() as f64 + 0.005 * (w[0] * w[0] + w[1] * w[1])
    };
    let b = m.score([0.0, 0.0]);
    let w = [m.score([1.0, 0.0]) - b, m.score([0.0, 1.0]) - b];
    let best = objective(w, b);
    // Không phép nhích ngẫu nhiên nào tốt hơn đáng kể: bài toán lồi nên đây là gần tối ưu.
    let mut rng = Rng::new(9);
    for _ in 0..2000 {
        let o = objective([w[0] + 0.3 * rng.normal(), w[1] + 0.3 * rng.normal()], b + 0.3 * rng.normal());
        assert!(o > best - 2e-3, "{o} < {best}");
    }
}

#[test]
fn knn_matches_brute_force_for_every_k() {
    let d = plane(Shape::Overlap, 70, 0.5);
    let mut m = build(Spec::Knn { k: 1, metric: Metric::Euclidean }, d.clone());
    for k in [1, 3, 9, 41, 97] {
        m.set_k(k);
        for &i in &d.test {
            let p = d.p[i];
            let mut order = d.train.clone();
            order.sort_by(|&a, &b| {
                let f = |j: usize| (d.p[j][0] - p[0]).hypot(d.p[j][1] - p[1]);
                f(a).total_cmp(&f(b))
            });
            let votes: f64 = order[..k].iter().map(|&j| d.sign(j)).sum();
            assert!((m.scores()[i] - votes / k as f64).abs() < 1e-12);
        }
    }
    m.set_k(4);
    assert_eq!(m.neighbors([0.0, 0.0]).unwrap().indices.len(), 3);
    assert_eq!(m.curve().unwrap()[0][1], 1.0);
}

#[test]
fn tiny_and_degenerate_sets_do_not_panic() {
    for p in [vec![[0.0, 0.0], [1.0, 1.0]], vec![[1.0, 1.0], [1.0, 1.0]], vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]] {
        let y: Vec<u8> = (0..p.len()).map(|i| (i > 0) as u8).collect();
        let d = Arc::new(Plane::new(p.clone(), y, &vec![false; p.len()]));
        for spec in all_specs() {
            let mut m = run(spec, &d, 50);
            let (w, h) = m.resolution();
            let g = Grid { w, h, view: View { x0: -5.0, x1: 5.0, y0: -3.5, y1: 3.5 } };
            let mut row = vec![0.0; w];
            m.fill_row(&g, 0, &mut row);
            assert!(row.iter().all(|v| v.is_finite()), "{spec:?} {p:?}");
            m.curve();
            m.summary();
        }
    }
}

/// Dữ liệu cố định để đối chiếu với bản JavaScript gốc.
fn fixed_plane() -> Arc<Plane> {
    let n = 120;
    let y: Vec<u8> = (0..n).map(|i| (i % 2 == 0) as u8).collect();
    let p = (0..n)
        .map(|i| {
            let (s, t) = (if i % 2 == 0 { 1.0 } else { -1.0 }, i as f64);
            [1.2 * s + 1.1 * (1.7 * t).sin(), 0.8 * s + 1.1 * (2.3 * t).cos()]
        })
        .collect();
    Arc::new(Plane::new(p, y, &vec![false; n]))
}

fn robust(c: f64, t: f64, rounds: Option<Rounds>, d: &Arc<Plane>, limit: usize) -> robust::Robust {
    let mut m = robust::Robust::new(d.clone(), c, t, TOL, rounds);
    assert!((0..limit).any(|_| m.step()), "chưa hội tụ: C={c} t={t}");
    m
}

#[test]
fn robust_matches_the_original_javascript() {
    // w do rsvm.js tính trên cùng dữ liệu, không sàng lọc, khoảng cách đối ngẫu 1e-11.
    for (c, t, w) in [
        (0.05, 0.1, [0.80367303, 0.59638510]),
        (0.01, 0.5, [0.48150653, 0.31331272]),
        (1.0, 0.3, [1.53248711, 1.03321717]),
        (5.0, 0.0, [4.65554708, 0.75550804]),
        (0.05, 0.9, [0.51926880, 0.34761359]),
    ] {
        for rounds in [None, ROUNDS] {
            let m = robust(c, t, rounds, &fixed_plane(), 500);
            let off = (m.score([1.0, 0.0]) - w[0]).hypot(m.score([0.0, 1.0]) - w[1]);
            assert!(off < 2e-5, "C={c} t={t}: lệch {off:.1e}");
        }
    }
}

/// Nghiệm có và không sàng lọc phải trùng nhau trên mọi bộ dữ liệu có sẵn.
#[test]
fn both_robust_solvers_agree_on_every_dataset() {
    let (mut worst, mut slowest) = ([0.0f64; 2], 0);
    let mut visits = [0, 0];
    for f in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/data")).unwrap() {
        let f = f.unwrap().path();
        let table = Table::parse(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let ds = table.dataset(table.header.len() - 1).unwrap();
        let (rows, y) = select(&ds, None, 1);
        let t = split(&y, 0.3, 1);
        let p = project(&ds, &rows, &t, Method::Pca, true, [0, 1]).p;
        let d = Arc::new(Plane::new(p, y, &t));
        for c in [0.01, 0.05, 1.0, 5.0] {
            for rho in [0.0, 0.1, 0.5, 0.9] {
                let solve = |rounds| robust::Robust::new(d.clone(), c, rho, TOL, rounds).solve(20_000, |_| ());
                let (a, b) = (solve(None), solve(ROUNDS));
                let at = format!("{} C={c} t={rho}", f.display());
                assert!(a.converged && b.converged, "{at}: chưa hội tụ");
                let off = (a.w[0] - b.w[0]).hypot(a.w[1] - b.w[1]);
                // Lồi mạnh: mỗi nghiệm cách nghiệm đúng không quá √(2·gap).
                assert!(off <= a.radius() + b.radius() + 1e-9, "{at}: lệch {off:.1e}");
                assert!(off < 5e-5, "{at}: lệch {off:.1e}");
                // Không mẫu nào ngoài dải sai số được hai nghiệm phân loại khác nhau.
                for q in &d.p {
                    let s = [a.w, b.w].map(|w| w[0] * q[0] + w[1] * q[1]);
                    assert!(s[0] * s[1] > 0.0 || s[0].abs() <= off * q[0].hypot(q[1]) + 1e-12, "{at}");
                }
                worst = [worst[0].max(off), worst[1].max((a.primal - b.primal).abs())];
                slowest = slowest.max(a.epochs).max(b.epochs);
                visits = [visits[0] + a.visits, visits[1] + b.visits];
            }
        }
    }
    println!("lệch w tối đa {:.1e}, lệch P {:.1e}, epoch tối đa {slowest}, lượt mẫu {visits:?}", worst[0], worst[1]);
    assert!(worst[1] < 2e-8 && visits[1] < visits[0]);
}

#[test]
fn screening_is_safe_and_keeps_the_optimum() {
    for shape in [Shape::Gaussian, Shape::Overlap, Shape::Moons, Shape::Circles] {
        let d = plane(shape, 300, 0.4);
        for c in [0.01, 0.05, 1.0, 5.0] {
            for t in [0.0, 0.1, 0.5, 0.9] {
                let (a, b) = (robust(c, t, None, &d, 20_000), robust(c, t, ROUNDS, &d, 20_000));
                let (p, q) = (a.objective().unwrap()[0], b.objective().unwrap()[0]);
                assert!((p - q).abs() <= 2e-8 + 1e-11 * p, "{shape:?} C={c} t={t}: {p} {q}");
                // Nghiệm không sàng lọc phải đồng ý với mọi kết luận của sàng lọc.
                let LossKind::RobustHinge(pad) = a.loss_kind() else { panic!() };
                let v = b.screening(&VIEW).unwrap().verdicts;
                for &i in &d.train {
                    let psi = d.sign(i) * a.scores()[i] - pad;
                    assert!(v[i] != Verdict::Removed || psi > 1.0 - 5e-3, "{shape:?} C={c} t={t}: R {psi}");
                    assert!(v[i] != Verdict::Bound || psi < 1.0 + 5e-3, "{shape:?} C={c} t={t}: S {psi}");
                }
            }
        }
    }
}

#[test]
fn screening_curves_lie_on_their_bounds() {
    let d = fixed_plane();
    let mut m = robust::Robust::new(d, 0.05, 0.1, TOL, ROUNDS);
    let mut seen = [0, 0];
    for _ in 0..30 {
        m.step();
        let w = [m.score([1.0, 0.0]), m.score([0.0, 1.0])];
        let norm = w[0].hypot(w[1]);
        let LossKind::RobustHinge(pad) = m.loss_kind() else { panic!() };
        let [p, q] = m.objective().unwrap();
        let (rho, r) = (pad / norm, (2.0 * (p - q)).sqrt());
        let curves = m.screening(&VIEW).unwrap().curves;
        for (k, side) in [(0, -1.0), (1, 1.0)] {
            for x in curves[k].iter().flatten() {
                let bound = m.score(*x).abs() - rho * (norm - side * r).max(0.0) + side * r * x[0].hypot(x[1]);
                // Đường UB có thể vòng qua phía sau gốc, nơi ⟨w, x⟩ đổi dấu.
                let other = -m.score(*x).abs() - rho * (norm - side * r).max(0.0) + side * r * x[0].hypot(x[1]);
                assert!((bound - 1.0).abs() < 1e-6 || (other - 1.0).abs() < 1e-6, "{k}: {bound} {other}");
                seen[k] += 1;
            }
        }
    }
    assert!(seen[0] > 1000 && seen[1] > 1000, "{seen:?}");
}
