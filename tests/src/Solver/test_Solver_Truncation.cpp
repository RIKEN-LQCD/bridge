// Check iteration exhaustion and reuse through the public solver interfaces.
#include "test.h"
#include "Communicator/communicator.h"
#include "Field/field_F.h"
#include "Field/field_G.h"
#include "Fopr/fopr_Wilson.h"
#include "Solver/solver.h"
#include "Solver/shiftsolver_CG.h"

#if defined(USE_TESTMANAGER_AUTOREGISTER) && !defined(USE_GROUP_SU2)
namespace {
  int check_solver(const std::string& name, Fopr& op, const Field& b)
  {
    const std::string mode = (name == "CG") ? "DdagD" : "D";
    op.set_mode(mode);
    Parameters p;
    p.set_string("verbose_level", "Crucial");
    p.set_int("maximum_number_of_iteration", 1);
    p.set_int("maximum_number_of_restart", 1);
    p.set_double("convergence_criterion_squared", 1.0e-20);
    p.set_bool("use_initial_guess", false);
    p.set_double("Omega_tolerance", 0.6);
    p.set_int("number_of_orthonormal_vectors", 2);
    p.set_double("tolerance_for_DynamicSelection_of_L", 0.1);
    unique_ptr<Solver> solver(Solver::New(name, &op, p));
    if (!solver.get()) return 1;

    Field_F x;
    x.set(1.0);
    int n = -1;
    double diff = -1.0;
    int errors = 0;
#pragma omp parallel
    {
      solver->solve(x, b, n, diff);
    }
    if (n <= 0 || !(diff > 1.0e-10) || op.get_mode() != mode) ++errors;
    Field_F r;
    op.mult(r, x);
    axpy(r, -1.0, b);
    const double residual = sqrt(r.norm2() / b.norm2());
    if (name == "CGNR") {
      // CGNR reports the relative residual of the normal equations.
      Field_F dr, db;
      op.mult_dag(dr, r);
      op.mult_dag(db, b);
      if (!(fabs(sqrt(dr.norm2() / db.norm2()) - diff) < 1.0e-12)) ++errors;
    } else if (!(fabs(residual - diff) < 1.0e-12)) {
      ++errors;
    }
    if (!(residual > 1.0e-10)) ++errors;

    n = 0;
    p.set_int("maximum_number_of_iteration", 200);
    solver->set_parameters(p);
#pragma omp parallel
    {
      solver->solve(x, b, n, diff);
    }
    if (n <= 0 || !(diff >= 0 && diff < 1.0e-10) || op.get_mode() != mode) ++errors;
    op.mult(r, x);
    axpy(r, -1.0, b);
    if (!(r.norm2() < 1.0e-18 * b.norm2())) ++errors;
    if (errors) vout.crucial("Truncation test failed for %s.\n", name.c_str());
    return errors;
  }

  int check_shifts(Fopr& op, const Field& b)
  {
    op.set_mode("DdagD");
    Parameters p;
    p.set_string("verbose_level", "Crucial");
    p.set_int("number_of_shifts", 2);
    p.set_int("maximum_number_of_iteration", 1);
    p.set_double("convergence_criterion_squared", 1.0e-20);
    Shiftsolver_CG cg(&op, p);
    AShiftsolver<Field>& solver = cg;
    std::vector<double> shifts(2, 0.0);
    shifts[1] = 0.1;
    std::vector<Field> x(2, b.clone());
    x[0].set(1.0);
    x[1].set(1.0);
    int n = -1;
    double diff = -1.0;
    int errors = 0;
#pragma omp parallel
    {
      solver.solve(x, shifts, b, n, diff);
    }
    double max_diff = 0.0;
    for (int i = 0; i < 2; ++i) {
      Field_F r;
      op.mult(r, x[i]);
      axpy(r, shifts[i], x[i]);
      axpy(r, -1.0, b);
      const double residual = sqrt(r.norm2() / b.norm2());
      if (!(residual > 1.0e-10)) ++errors;
      if (residual > max_diff) max_diff = residual;
    }
    if (n != 1 || !(fabs(max_diff - diff) < 1.0e-12)) ++errors;

    n = 0;
    p.set_int("maximum_number_of_iteration", 200);
    solver.set_parameters(p);
#pragma omp parallel
    {
      solver.solve(x, shifts, b, n, diff);
    }
    if (n <= 0 || !(diff >= 0 && diff < 1.0e-9)) ++errors;
    for (int i = 0; i < 2; ++i) {
      Field_F r;
      op.mult(r, x[i]);
      axpy(r, shifts[i], x[i]);
      axpy(r, -1.0, b);
      if (!(r.norm2() < 1.0e-18 * b.norm2())) ++errors;
    }
    return errors;
  }

  int truncation()
  {
    Field_G U(CommonParameters::Nvol(), CommonParameters::Ndim());
    U.set_unit();
    Parameters p;
    p.set_string("verbose_level", "Crucial");
    p.set_string("gamma_matrix_type", "Chiral");
    p.set_double("hopping_parameter", 0.08);
    p.set_int_vector("boundary_condition", std::vector<int>(4, 1));
    Fopr_Wilson op(p);
    op.set_config(&U);
    Field_F b;
    b.set(0.0);
    b.set(0, 2.0);
    const char *names[] = {
      "CG", "CGNE", "CGNR", "BiCGStab_Cmplx", "BiCGStab_L_Cmplx",
      "BiCGStab_DS_L_Cmplx", "BiCGStab_IDS_L_Cmplx", "GMRES_m_Cmplx"
    };
    int errors = 0;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
      errors += check_solver(names[i], op, b);
    }
    errors += check_shifts(op, b);
    return Test::verify(Communicator::reduce_sum(double(errors)), 0);
  }

  const bool registered = TestManager::RegisterTest("Solver.Truncation", truncation);
}
#endif
