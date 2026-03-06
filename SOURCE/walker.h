/******************** ALL RIGHTS RESERVED ***********************
*****************************************************************
    _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/  Scuola 
   _/        _/    _/       _/       _/  _/   Internazionale
  _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/    Superiore di
     _/    _/        _/       _/   _/  _/     Studi 
_/_/_/    _/    _/_/_/   _/_/_/   _/  _/      Avanzati 
*****************************************************************
*****************************************************************/

#ifndef __Walker__
#define __Walker__


using namespace std;
using Eigen::VectorXd;
using Eigen::MatrixXd;
using Eigen::ArrayXi;
using Eigen::ArrayXXi;

class Walker {

private:
  ArrayXi _iconf;

  double _local_energy;
  double _UonT;

  ArrayXi _imulti; 
  Eigen::Tensor<int, 3> _ivic;
  ArrayXXi _distances; 
  Random _rnd;

  int _L_Jastrow;
  double * _vpot;
  VectorXd _vpot_exp;
  VectorXd  _tabpip;
  double _costtabpip;
  VectorXd _O_x_vpot;
  
  double _filling;
  int _Nbosons;
  // Variables to perform hopping and spin flip with Metropolis
  int _distance_to_move;
  int _where_to_move;
  int _l_index;
  int _m_index;
  int _lowering_index;
  int _raising_index;
  int _count_accept_SpinFlip;
  int _tot_SpinFlip;

  Eigen::MatrixXd _fake_vij;
protected:

public:
  // constructors
  Walker();
  // destructor
  ~Walker();
  // methods
  void initialize(double* vpot, int L_Jastrow, double filling, double UonT, ArrayXi & imulti, Eigen::Tensor<int, 3> & ivic, ArrayXXi & distances );
  void initRand(int rank);
  void inittabpip();
  bool Check_boson_numbers();
  bool Metropolis_step_NN_SpinFlip();
  bool Metropolis_step_LR_SpinFlip();
  void local_energy();
  double get_energy();
  double get_NN_SpinFlip_acceptance();

  void compute_O_x_vpot();
  void compute_O_x(VectorXd & O_x_in);

  //void translate_x(VectorXd& vec_antani); 
  //void translate_y(VectorXd& vec_antani); 
  //VectorXd correlation(VectorXd& n_density);
  //VectorXd correlation_SpSm(VectorXd& n_density);
  //VectorXd single_comp_Fourier(const VectorXd& corr_L_distance, double kx, double ky);
  //VectorXd Fourier_corr(const VectorXd& correlation);
  //void add_SpSmr_SpSmq(VectorXd & SpSmr_in, VectorXd & SpSmq_in);
  //void add_SzSzr_SzSzq(VectorXd & SzSzr_in, VectorXd & SzSzq_in);

  // For debug
  void print_tabpip();
  void print_iconf();
  void set_iconf(int* iconf_new);
  double compute_Jastrow();
  double compute_Jastrow_mat();
  void compute_Jastrow_nosym_test(int n);
  void compute_Jastrow_test(int n);

};


#endif // __Walker__

/******************** ALL RIGHTS RESERVED ***********************
*****************************************************************
    _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/  Scuola 
   _/        _/    _/       _/       _/  _/   Internazionale
  _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/    Superiore di
     _/    _/        _/       _/   _/  _/     Studi 
_/_/_/    _/    _/_/_/   _/_/_/   _/  _/      Avanzati 
*****************************************************************
*****************************************************************/
