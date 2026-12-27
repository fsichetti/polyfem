// The conservative Jacobian checks posed on miso2 (see Validity.hpp). One element at a
// time: its coordinate maps are built in Bernstein form from the control points
// (fromLagrange, or fromBernstein when the control points are Bernstein coefficients),
// det J by miso2's combinators (derivative, products), and then
//  - static: solve(det J <= threshold) with findOne over the reference simplex;
//  - continuous: minimize t subject to det J <= threshold on simplex x [0, 1], the
//    t-elimination (the map is linear in t).
// This is the same posing as miso2's examples/cgv.cpp, with polyfem's node order mapped
// onto miso2's Bernstein lattice from the node coordinates. An element with a collapsed
// corner declares det J's known zero there (degenerateAt) and runs the same searches.
#include <polyfem/miso2/Validity.hpp>

#include <miso2/Convert.hpp>
#include <miso2/Degenerate.hpp>
#include <miso2/miso2.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <vector>
#include <stdexcept>
#include <string>

namespace polyfem::validity
{
	namespace
	{
		using miso2::Interval;

		constexpr double inf = std::numeric_limits<double>::infinity();

		std::string element_name(const int dim, const int order)
		{
			return (dim == 2 ? "triangle" : dim == 3 ? "tetrahedron"
													 : "element of dimension " + std::to_string(dim))
				   + std::string(" of order ") + std::to_string(order);
		}

		/// Number of nodes of a simplex element of this dimension and degree.
		template <unsigned Dim, unsigned Deg>
		constexpr unsigned n_nodes = miso2::binomial(Deg + Dim, Dim);

		/// The lattice multi-index of polyfem node i, from its coordinates: node i sits at
		/// alpha / Deg with alpha_c = Deg x_c for c < Dim and the last part the remainder.
		template <unsigned Dim, unsigned Deg>
		std::array<unsigned, Dim + 1> lattice_multi_index(const Eigen::MatrixXd &nodes, const unsigned i)
		{
			std::array<unsigned, Dim + 1> alpha{};
			unsigned sum = 0;
			for (unsigned c = 0; c < Dim; ++c)
			{
				const double scaled = Deg * nodes(i, c);
				const double a = std::round(scaled);
				if (!(a >= 0) || std::abs(scaled - a) > 1e-9)
					throw std::invalid_argument("validity: node " + std::to_string(i) + " of a " + element_name(Dim, Deg) + " is not on the principal lattice");
				alpha[c] = static_cast<unsigned>(a);
				sum += alpha[c];
			}
			if (sum > Deg)
				throw std::invalid_argument("validity: node " + std::to_string(i) + " of a " + element_name(Dim, Deg) + " lies outside the reference simplex");
			alpha[Dim] = Deg - sum;
			return alpha;
		}

		/// polyfem node i -> miso2 lattice index, from the node coordinates
		/// (lattice_multi_index). Checked to be a bijection.
		template <unsigned Dim, unsigned Deg>
		std::array<unsigned, n_nodes<Dim, Deg>> compute_permutation(const Eigen::MatrixXd &nodes)
		{
			constexpr unsigned N = n_nodes<Dim, Deg>;
			if (nodes.rows() != N || nodes.cols() != Dim)
				throw std::invalid_argument("validity: " + std::to_string(nodes.rows()) + "x" + std::to_string(nodes.cols()) + " node coordinates for a " + element_name(Dim, Deg));
			std::array<unsigned, N> perm{};
			std::array<bool, N> seen{};
			for (unsigned i = 0; i < N; ++i)
			{
				const unsigned k = miso2::latticeIndex<Dim, Deg>(lattice_multi_index<Dim, Deg>(nodes, i));
				if (k >= N || seen[k])
					throw std::invalid_argument("validity: the nodes of a " + element_name(Dim, Deg) + " do not map onto the lattice one to one");
				seen[k] = true;
				perm[i] = k;
			}
			return perm;
		}

		/// The permutation of (Dim, Deg), computed once: polyfem's nodes of one order never
		/// change, which is checked against the coordinates of the first call.
		template <unsigned Dim, unsigned Deg>
		const std::array<unsigned, n_nodes<Dim, Deg>> &permutation(const Eigen::MatrixXd &nodes)
		{
			static const Eigen::MatrixXd first = nodes;
			static const auto perm = compute_permutation<Dim, Deg>(first);
			if (nodes.rows() != first.rows() || nodes.cols() != first.cols() || !(nodes.array() == first.array()).all())
				throw std::invalid_argument("validity: the node coordinates of a " + element_name(Dim, Deg) + " differ from an earlier call");
			return perm;
		}

		/// miso2's corner index of polyfem node `vertex`, which must be a vertex of the
		/// simplex: the index c of the barycentric coordinate that is 1 there (c < Dim the
		/// Cartesian vertex e_c, c = Dim the origin), which is where the lattice multi-index
		/// of the node is Deg e_c.
		template <unsigned Dim, unsigned Deg>
		unsigned corner_of(const Eigen::MatrixXd &nodes, const int vertex)
		{
			if (vertex < 0 || static_cast<unsigned>(vertex) >= n_nodes<Dim, Deg> || nodes.rows() != n_nodes<Dim, Deg> || nodes.cols() != Dim)
				throw std::invalid_argument("validity: no node " + std::to_string(vertex) + " in a " + element_name(Dim, Deg));
			const auto alpha = lattice_multi_index<Dim, Deg>(nodes, static_cast<unsigned>(vertex));
			for (unsigned c = 0; c <= Dim; ++c)
				if (alpha[c] == Deg)
					return c;
			throw std::invalid_argument("validity: node " + std::to_string(vertex) + " of a " + element_name(Dim, Deg) + " is not a vertex, so it cannot carry a known zero");
		}

		/// The first Dim entries of a miso2 witness as a row vector.
		template <unsigned Dim>
		Eigen::RowVectorXd point(const std::array<double, miso2::maxDimension> &w)
		{
			Eigen::RowVectorXd p(Dim);
			for (unsigned c = 0; c < Dim; ++c)
				p(c) = w[c];
			return p;
		}

		/// A simplex element of dimension Dim and order Deg, and the problems posed on it.
		template <unsigned Dim, unsigned Deg>
		struct Element
		{
			static constexpr unsigned N = n_nodes<Dim, Deg>;
			/// The reference simplex, and the reference simplex times [0, 1].
			using Space = miso2::Domain<Dim>;
			using SpaceTime = miso2::Domain<Dim, 1>;
			/// One coordinate of the map, and of the map moving linearly in time.
			using Map = miso2::Polynomial<Space, Deg>;
			using MovingMap = miso2::Polynomial<SpaceTime, Deg, 1>;

			/// det J of the map with coordinates x (static or moving): every derivative is in
			/// factor 0, the reference simplex, along its Cartesian coordinates.
			template <typename P>
			static auto det_jacobian(const std::array<P, Dim> &x)
			{
				if constexpr (Dim == 2)
				{
					return miso2::derivative<0, 0>(x[0]) * miso2::derivative<0, 1>(x[1])
						   - miso2::derivative<0, 0>(x[1]) * miso2::derivative<0, 1>(x[0]);
				}
				else
				{
					const auto a0 = miso2::derivative<0, 0>(x[0]), a1 = miso2::derivative<0, 0>(x[1]), a2 = miso2::derivative<0, 0>(x[2]);
					const auto b0 = miso2::derivative<0, 1>(x[0]), b1 = miso2::derivative<0, 1>(x[1]), b2 = miso2::derivative<0, 1>(x[2]);
					const auto c0 = miso2::derivative<0, 2>(x[0]), c1 = miso2::derivative<0, 2>(x[1]), c2 = miso2::derivative<0, 2>(x[2]);
					return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
				}
			}

			/// Coordinate c of the static map: nodal values rest + disp, summed in interval
			/// arithmetic, in lattice order, then the Lagrange interpolant in Bernstein form.
			static Map coordinate(const Eigen::MatrixXd &rest, const Eigen::MatrixXd &disp, const unsigned c, const std::array<unsigned, N> &perm)
			{
				miso2::IntervalVector<N> v;
				miso2::roundUpward([&] {
					for (unsigned i = 0; i < N; ++i)
						v[perm[i]] = Interval(rest(i, c)) + Interval(disp(i, c));
				});
				return miso2::fromLagrange<Map>(v);
			}

			/// Coordinate c of the moving map: rest + [d0_lo, d0_hi] at t = 0 and rest + [d1_lo, d1_hi]
			/// at t = 1 (the two values of each node are consecutive: the time factor is the last, of
			/// degree 1).
			static MovingMap moving_coordinate(
				const Eigen::MatrixXd &rest,
				const Eigen::MatrixXd &d0_lo, const Eigen::MatrixXd &d0_hi,
				const Eigen::MatrixXd &d1_lo, const Eigen::MatrixXd &d1_hi,
				const unsigned c, const std::array<unsigned, N> &perm)
			{
				miso2::IntervalVector<2 * N> v;
				miso2::roundUpward([&] {
					for (unsigned i = 0; i < N; ++i)
					{
						v[2 * perm[i]] = Interval(rest(i, c)) + Interval(d0_lo(i, c), d0_hi(i, c));
						v[2 * perm[i] + 1] = Interval(rest(i, c)) + Interval(d1_lo(i, c), d1_hi(i, c));
					}
				});
				return miso2::fromLagrange<MovingMap>(v);
			}

			/// Coordinate c of the map from Bernstein coefficients in [lo, hi] plus disp (the
			/// control points of a DegenerateMesh), summed in interval arithmetic.
			static Map bernstein_coordinate(const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi, const Eigen::MatrixXd &disp, const unsigned c, const std::array<unsigned, N> &perm)
			{
				miso2::IntervalVector<N> v;
				miso2::roundUpward([&] {
					for (unsigned i = 0; i < N; ++i)
						v[perm[i]] = Interval(lo(i, c), hi(i, c)) + Interval(disp(i, c));
				});
				return Map::fromBernstein(v);
			}

			/// Coordinate c of the moving map from Bernstein coefficients in [lo, hi] plus
			/// [d0_lo, d0_hi] at t = 0 and [d1_lo, d1_hi] at t = 1, laid out as in
			/// moving_coordinate (the Bernstein coefficients of degree 1 in t are the values at
			/// the endpoints).
			static MovingMap moving_bernstein_coordinate(
				const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi,
				const Eigen::MatrixXd &d0_lo, const Eigen::MatrixXd &d0_hi,
				const Eigen::MatrixXd &d1_lo, const Eigen::MatrixXd &d1_hi,
				const unsigned c, const std::array<unsigned, N> &perm)
			{
				miso2::IntervalVector<2 * N> v;
				miso2::roundUpward([&] {
					for (unsigned i = 0; i < N; ++i)
					{
						v[2 * perm[i]] = Interval(lo(i, c), hi(i, c)) + Interval(d0_lo(i, c), d0_hi(i, c));
						v[2 * perm[i] + 1] = Interval(lo(i, c), hi(i, c)) + Interval(d1_lo(i, c), d1_hi(i, c));
					}
				});
				return MovingMap::fromBernstein(v);
			}

			/// The coordinate maps from Bernstein coefficients (bernstein_coordinate), after a
			/// size check of the enclosures.
			static std::array<Map, Dim> bernstein_coordinates(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi, const Eigen::MatrixXd &disp)
			{
				const auto &perm = permutation<Dim, Deg>(nodes);
				if (lo.rows() != N || lo.cols() != Dim || hi.rows() != N || hi.cols() != Dim || disp.rows() != N || disp.cols() != Dim)
					throw std::invalid_argument("validity: control points of the wrong size for a " + element_name(Dim, Deg));
				std::array<Map, Dim> x;
				for (unsigned c = 0; c < Dim; ++c)
					x[c] = bernstein_coordinate(lo, hi, disp, c, perm);
				return x;
			}

			static std::array<Map, Dim> coordinates(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &rest, const Eigen::MatrixXd &disp)
			{
				const auto &perm = permutation<Dim, Deg>(nodes);
				std::array<Map, Dim> x;
				for (unsigned c = 0; c < Dim; ++c)
					x[c] = coordinate(rest, disp, c, perm);
				return x;
			}

			/// The basis table of the det J shape at the points uv (one per row, Cartesian), built
			/// once per point set and thread: the energy evaluates every element at the same
			/// quadrature points, and at a few refined rules besides, so the sets are few and the
			/// table makes an evaluation one dot product per point (miso2 EvaluationTable). Per
			/// thread so that the parallel energy evaluation takes no lock (a table costs about
			/// 20 us per point to build, once).
			template <typename Det>
			static const typename Det::EvaluationTable &evaluation_table(const Eigen::MatrixXd &uv)
			{
				using Table = typename Det::EvaluationTable;
				thread_local std::vector<std::pair<Eigen::MatrixXd, std::unique_ptr<const Table>>> tables;
				for (const auto &[points, table] : tables)
					if (points.rows() == uv.rows() && (points.array() == uv.array()).all())
						return *table;
				std::vector<double> coordinates(static_cast<std::size_t>(uv.rows()) * Dim); // point by point, as fromCartesian reads them
				for (Eigen::Index k = 0; k < uv.rows(); ++k)
					for (unsigned c = 0; c < Dim; ++c)
						coordinates[static_cast<std::size_t>(k) * Dim + c] = uv(k, c);
				tables.emplace_back(uv, std::make_unique<const Table>(Table::fromCartesian(coordinates)));
				return *tables.back().second;
			}

			/// Enclosures of det J at the reference points uv (one per row), as the energy needs
			/// them: miso2's evaluation of the Bernstein form at the table's points, which encloses
			/// the exact points (the last barycentric coordinate is formed in intervals) and covers
			/// the coefficients' error.
			template <typename Det>
			static std::pair<Eigen::VectorXd, Eigen::VectorXd> evaluate_at(const Det &det, const Eigen::MatrixXd &uv)
			{
				if (uv.cols() != Dim)
					throw std::invalid_argument("validity: reference points of dimension " + std::to_string(uv.cols()) + " for a " + element_name(Dim, Deg));
				const auto &table = evaluation_table<Det>(uv);
				std::vector<Interval> values(table.points);
				det.values(table, values);
				const Eigen::Index n = uv.rows();
				Eigen::VectorXd lo(n), hi(n);
				for (Eigen::Index k = 0; k < n; ++k)
				{
					lo(k) = lower(values[k]);
					hi(k) = upper(values[k]);
				}
				return {lo, hi};
			}

			static std::pair<Eigen::VectorXd, Eigen::VectorXd> evaluate(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &rest, const Eigen::MatrixXd &disp, const Eigen::MatrixXd &uv)
			{
				return evaluate_at(det_jacobian(coordinates(nodes, rest, disp)), uv);
			}

			/// Is there a point with det J <= threshold? solve with findOne on the leaves m of det
			/// (h its handle; leaves(det), or leaves(degenerateAt(det, ...)) for a known zero at
			/// corner `excluded` of the simplex, -1 for none): the first vertex found with
			/// det J <= threshold is the witness; rejecting every box certifies the element; the
			/// depth cap and the memory cap (Parameters::maxMemory, 1 GiB of regions and stack, so
			/// a det J flat at the threshold over a region cannot grow without bound) make it give
			/// up, which counts as invalid.
			template <typename Det, typename Leaves, typename Handle>
			static StaticResult static_search(const Det &det, const Leaves &m, const Handle &h, const double threshold, const unsigned max_depth, const int excluded)
			{
				StaticResult r;
				miso2::Parameters params;
				params.findOne = true;
				params.maxDepth = max_depth;
				const auto s = miso2::solve(m, params, h <= threshold);
				r.boxes = s.boxes;
				if (s.found)
				{
					r.invalid = true;
					r.witness = point<Dim>(s.witness);
					return r;
				}
				if (!s.unresolved)
					return r; // every box rejected: det J > threshold throughout
				// Given up: ambiguous counts as invalid; point at the deepest box left
				// undecided, at the vertex where det J reaches lowest, never the known zero
				// (the search never samples it, and det J is 0 there by construction).
				r.invalid = r.gave_up = true;
				if (s.regions.empty())
					return r;
				const auto *deepest = &s.regions.front();
				for (const auto &region : s.regions)
					if (region.depth > deepest->depth)
						deepest = &region;
				double best = inf;
				std::array<std::array<double, 4>, 1> lam{};
				for (unsigned c = 0; c <= Dim; ++c)
				{
					double sum = 0;
					for (unsigned k = 0; k < Dim; ++k)
						sum += lam[0][k] = deepest->simplex[0].v[c][k];
					lam[0][Dim] = 1 - sum;
					if (excluded >= 0 && lam[0][excluded] == 1)
						continue;
					const double value = lower(det(lam));
					if (value < best || r.witness.size() == 0)
					{
						best = value;
						r.witness.resize(Dim);
						for (unsigned k = 0; k < Dim; ++k)
							r.witness(k) = lam[0][k];
					}
				}
				return r;
			}

			static StaticResult static_check(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &rest, const Eigen::MatrixXd &disp, const double threshold, const unsigned max_depth)
			{
				const auto det = det_jacobian(coordinates(nodes, rest, disp));
				if constexpr (Deg == 1)
				{
					// det J is constant: valid iff its enclosure lies above the threshold
					StaticResult r;
					const auto b = det.bernstein();
					r.invalid = !(lower(b[0]) > threshold);
					return r;
				}
				else
				{
					auto [m, h] = miso2::leaves(det);
					return static_search(det, m, h, threshold, max_depth, -1);
				}
			}

			/// The corner of the known zero of det J declared by a DegenerateMesh element
			/// (Validity.hpp): that of polyfem node `vertex` when order > 0; order 0 is no known
			/// zero, whatever `vertex` (degenerateAt with order 0 runs the same search unmarked).
			static unsigned known_zero_corner(const Eigen::MatrixXd &nodes, const int vertex, const unsigned order)
			{
				return order > 0 ? corner_of<Dim, Deg>(nodes, vertex) : 0;
			}

			static StaticResult static_check_bernstein(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi, const Eigen::MatrixXd &disp, const int vertex, const unsigned order, const unsigned max_depth)
			{
				const unsigned corner = known_zero_corner(nodes, vertex, order);
				const auto det = det_jacobian(bernstein_coordinates(nodes, lo, hi, disp));
				auto [m, h] = miso2::leaves(miso2::degenerateAt(det, 0, corner, order));
				return static_search(det, m, h, 0., max_depth, order > 0 ? int(corner) : -1);
			}

			/// The first t with det J <= threshold: minimize t on the leaves m of det (h its handle)
			/// and t (its handle t; leaves(det, variable<SpaceTime, 1, 0>()), det marked with its
			/// known zero or not): the objective is the coordinate of the last factor, which
			/// minimize eliminates.
			template <typename Leaves, typename Handle, typename Time>
			static ContinuousResult continuous_search(const Leaves &m, const Handle &h, const Time &t, const double threshold, const double gap, const unsigned max_depth, const unsigned max_iterations)
			{
				miso2::Parameters params;
				params.gap = gap;
				params.maxDepth = max_depth;
				params.maxIterations = max_iterations;
				// A bracket containing t = 0 never settles on the gap: the search goes on until
				// lower > 0 (the step the solver can take, however small), or upper = 0 (inverted at
				// t = 0 already), or a cap. An infeasible query, the step valid throughout, answers
				// lower = upper = infinity.
				params.requiredMinimum = 0;
				const miso2::Result res = miso2::minimize(m, params, t, h <= threshold);
				ContinuousResult r;
				r.lower = res.lower;
				r.upper = res.upper;
				r.unresolved = res.unresolved;
				r.iteration_cap = res.iterationCapReached;
				r.boxes = res.boxes;
				if (std::isfinite(res.upper))
					r.witness = point<Dim>(res.witness); // the other factors only: the simplex point
				return r;
			}

			static void check_gap(const double gap)
			{
				if (!(gap > 0))
					throw std::invalid_argument("validity: the gap of the continuous check must be positive");
			}

			static ContinuousResult continuous_check(
				const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &rest,
				const Eigen::MatrixXd &d0_lo, const Eigen::MatrixXd &d0_hi,
				const Eigen::MatrixXd &d1_lo, const Eigen::MatrixXd &d1_hi,
				const double threshold, const double gap, const unsigned max_depth, const unsigned max_iterations)
			{
				check_gap(gap);
				const auto &perm = permutation<Dim, Deg>(nodes);
				std::array<MovingMap, Dim> x;
				for (unsigned c = 0; c < Dim; ++c)
					x[c] = moving_coordinate(rest, d0_lo, d0_hi, d1_lo, d1_hi, c, perm);
				const auto det = det_jacobian(x);
				auto [m, h, t] = miso2::leaves(det, miso2::variable<SpaceTime, 1, 0>());
				return continuous_search(m, h, t, threshold, gap, max_depth, max_iterations);
			}

			static ContinuousResult continuous_check_bernstein(
				const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi,
				const Eigen::MatrixXd &d0_lo, const Eigen::MatrixXd &d0_hi,
				const Eigen::MatrixXd &d1_lo, const Eigen::MatrixXd &d1_hi,
				const int vertex, const unsigned order, const double gap, const unsigned max_depth, const unsigned max_iterations)
			{
				check_gap(gap);
				const unsigned corner = known_zero_corner(nodes, vertex, order);
				const auto &perm = permutation<Dim, Deg>(nodes);
				for (const Eigen::MatrixXd *b : {&lo, &hi, &d0_lo, &d0_hi, &d1_lo, &d1_hi})
					if (b->rows() != N || b->cols() != Dim)
						throw std::invalid_argument("validity: control points of the wrong size for a " + element_name(Dim, Deg));
				std::array<MovingMap, Dim> x;
				for (unsigned c = 0; c < Dim; ++c)
					x[c] = moving_bernstein_coordinate(lo, hi, d0_lo, d0_hi, d1_lo, d1_hi, c, perm);
				const auto det = det_jacobian(x);
				auto [m, h, t] = miso2::leaves(miso2::degenerateAt(det, 0, corner, order), miso2::variable<SpaceTime, 1, 0>());
				return continuous_search(m, h, t, 0., gap, max_depth, max_iterations);
			}

			/// Cubic Bernstein enclosures of a map of this order (Deg <= 3) with coefficients in
			/// [lo, hi]: Lagrange values unless bernstein, degree-elevated to 3.
			static std::pair<Eigen::MatrixXd, Eigen::MatrixXd> cubic_bernstein(
				const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &nodes3, const bool bernstein,
				const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi)
			{
				static_assert(Deg <= 3, "a map of order at most 3 is elevated to a cubic");
				using Cubic = miso2::Polynomial<Space, 3>;
				const auto &perm = permutation<Dim, Deg>(nodes);
				const auto &perm3 = permutation<Dim, 3>(nodes3);
				constexpr unsigned N3 = n_nodes<Dim, 3>;
				if (lo.rows() != N || lo.cols() != Dim || hi.rows() != N || hi.cols() != Dim)
					throw std::invalid_argument("validity: coefficient enclosures of the wrong size for a " + element_name(Dim, Deg));
				Eigen::MatrixXd out_lo(N3, Dim), out_hi(N3, Dim);
				for (unsigned c = 0; c < Dim; ++c)
				{
					miso2::IntervalVector<N> v;
					miso2::roundUpward([&] {
						for (unsigned i = 0; i < N; ++i)
							v[perm[i]] = Interval(lo(i, c), hi(i, c));
					});
					const Map p = bernstein ? Map::fromBernstein(v) : miso2::fromLagrange<Map>(v);
					const Cubic q = miso2::elevate<3>(p);
					const auto b = q.bernstein();
					for (unsigned i = 0; i < N3; ++i)
					{
						out_lo(i, c) = lower(b[perm3[i]]);
						out_hi(i, c) = upper(b[perm3[i]]);
					}
				}
				return {out_lo, out_hi};
			}
		};

		/// Calls f(Element<Dim, Deg>{}) for the element of this dimension and order.
		template <typename F>
		auto dispatch(const int dim, const int order, F &&f)
		{
			switch (dim * 10 + order)
			{
			case 21:
				return f(Element<2, 1>{});
			case 22:
				return f(Element<2, 2>{});
			case 23:
				return f(Element<2, 3>{});
			case 24:
				return f(Element<2, 4>{});
			case 31:
				return f(Element<3, 1>{});
			case 32:
				return f(Element<3, 2>{});
			case 33:
				return f(Element<3, 3>{});
			case 34:
				return f(Element<3, 4>{});
			default:
				throw std::invalid_argument("validity: no check for a " + element_name(dim, order) + "; triangles and tetrahedra of order 1 to 4 are supported");
			}
		}

		/// As dispatch, for the cubic elements only (the degenerate checks' Bernstein control
		/// points are cubic).
		template <typename F>
		auto dispatch_p3(const int dim, F &&f)
		{
			switch (dim)
			{
			case 2:
				return f(Element<2, 3>{});
			case 3:
				return f(Element<3, 3>{});
			default:
				throw std::invalid_argument("validity: no degenerate check for a " + element_name(dim, 3) + "; cubic triangles and tetrahedra are supported");
			}
		}

		/// As dispatch, for the orders a cubic can be elevated from.
		template <typename F>
		auto dispatch_cubic(const int dim, const int order, F &&f)
		{
			switch (dim * 10 + order)
			{
			case 21:
				return f(Element<2, 1>{});
			case 22:
				return f(Element<2, 2>{});
			case 23:
				return f(Element<2, 3>{});
			case 31:
				return f(Element<3, 1>{});
			case 32:
				return f(Element<3, 2>{});
			case 33:
				return f(Element<3, 3>{});
			default:
				throw std::invalid_argument("validity: a " + element_name(dim, order) + " cannot be elevated to a cubic simplex");
			}
		}

		void check_depth(const unsigned max_depth)
		{
			if (max_depth > largest_max_depth)
				throw std::invalid_argument("validity: max_depth " + std::to_string(max_depth) + " exceeds " + std::to_string(largest_max_depth));
		}
	} // namespace

	bool checks_use_plain_malloc()
	{
		return eigen_plain_malloc; // this unit's Eigen
	}

	bool supported(const int dim, const int order)
	{
		return (dim == 2 || dim == 3) && order >= 1 && order <= 4;
	}

	StaticResult static_check(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp,
		const double threshold,
		const unsigned max_depth)
	{
		check_depth(max_depth);
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::static_check(local_nodes, rest, disp, threshold, max_depth);
		});
	}

	ContinuousResult continuous_check(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp0_lo, const Eigen::MatrixXd &disp0_hi,
		const Eigen::MatrixXd &disp1_lo, const Eigen::MatrixXd &disp1_hi,
		const double threshold,
		const double gap,
		const unsigned max_depth,
		const unsigned max_iterations)
	{
		check_depth(max_depth);
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::continuous_check(local_nodes, rest, disp0_lo, disp0_hi, disp1_lo, disp1_hi, threshold, gap, max_depth, max_iterations);
		});
	}

	std::pair<Eigen::VectorXd, Eigen::VectorXd> evaluate_jacobian(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp,
		const Eigen::MatrixXd &uv)
	{
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::evaluate(local_nodes, rest, disp, uv);
		});
	}

	std::pair<Eigen::VectorXd, Eigen::VectorXd> evaluate_jacobian_bernstein(
		const int dim,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp,
		const Eigen::MatrixXd &uv)
	{
		return dispatch_p3(dim, [&](auto element) {
			using E = decltype(element);
			return E::evaluate_at(E::det_jacobian(E::bernstein_coordinates(local_nodes, rest_lo, rest_hi, disp)), uv);
		});
	}

	StaticResult static_check_bernstein(
		const int dim,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp,
		const int vertex, const unsigned order,
		const unsigned max_depth)
	{
		check_depth(max_depth);
		return dispatch_p3(dim, [&](auto element) {
			return decltype(element)::static_check_bernstein(local_nodes, rest_lo, rest_hi, disp, vertex, order, max_depth);
		});
	}

	ContinuousResult continuous_check_bernstein(
		const int dim,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp0_lo, const Eigen::MatrixXd &disp0_hi,
		const Eigen::MatrixXd &disp1_lo, const Eigen::MatrixXd &disp1_hi,
		const int vertex, const unsigned order,
		const double gap,
		const unsigned max_depth,
		const unsigned max_iterations)
	{
		check_depth(max_depth);
		return dispatch_p3(dim, [&](auto element) {
			return decltype(element)::continuous_check_bernstein(local_nodes, rest_lo, rest_hi, disp0_lo, disp0_hi, disp1_lo, disp1_hi, vertex, order, gap, max_depth, max_iterations);
		});
	}

	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> cubic_bernstein_enclosure(
		const int dim, const int order, const bool bernstein,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &local_nodes3,
		const Eigen::MatrixXd &coeffs_lo, const Eigen::MatrixXd &coeffs_hi)
	{
		return dispatch_cubic(dim, order, [&](auto element) {
			return decltype(element)::cubic_bernstein(local_nodes, local_nodes3, bernstein, coeffs_lo, coeffs_hi);
		});
	}
} // namespace polyfem::validity
