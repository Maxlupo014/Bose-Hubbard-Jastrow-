/******************** ALL RIGHTS RESERVED ***********************
*****************************************************************
    _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/  Scuola 
   _/        _/    _/       _/       _/  _/   Internazionale
  _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/    Superiore di
     _/    _/        _/       _/   _/  _/     Studi 
_/_/_/    _/    _/_/_/   _/_/_/   _/  _/      Avanzati 
*****************************************************************
*****************************************************************/

#include <iostream>
#include <fstream>
#include "distances.h"
#include "random.h"
#include <math.h>
#include <algorithm>    // std::min
#include <Eigen>
#include <unsupported/Eigen/CXX11/Tensor>
#include "walker.h"

using Eigen::VectorXd;
using Eigen::MatrixXd;
using Eigen::ArrayXi;
using Eigen::ArrayXXi;
using Eigen::SelfAdjointEigenSolver;
using namespace std;

void Walker :: initialize(double* vpot, int L_Jastrow, double filling, double UonT, ArrayXi & imulti, Eigen::Tensor<int, 3> & ivic, ArrayXXi & distances ){//FT: mod

  _filling   = filling;
  _Nbosons   = (int)(L*filling); //FT: this is not nice
  _UonT=UonT;
  _imulti       =  imulti;
  _ivic         =  ivic;
  _distances    =  distances;

  _L_Jastrow            =  L_Jastrow;
  _vpot                 =  vpot;

  _fake_vij=Eigen::MatrixXd::Zero(L,L);
  _fake_vij = 0.5 * (_fake_vij + _fake_vij.transpose());
  


  _iconf = ArrayXi::Zero(L);

  for(int i=0; i<_Nbosons; i++){
    _iconf[_rnd.RandInt(0, Lx)*Ly+_rnd.RandInt(0, Ly)]+=1;//FT: It may start from a configuration whith doublons
  }

  //Jastrow
  _vpot_exp = VectorXd::Zero(N_distances+1);//FT: mod non servirà penso, per ora lo lascio perche in alcune funzioni del calolo osservabili viene ancora usato, ma tanto sono osservabili che non penso mis ervano e quindi verranno cancellate
  _O_x_vpot = VectorXd::Zero(_L_Jastrow);
  _tabpip =  VectorXd::Zero(L);//FT: mod Zeros
  _costtabpip=_vpot[0]-_vpot[1];//FT: ATTENTION

  inittabpip();//FT: mod

  _count_accept_SpinFlip=0;
  _tot_SpinFlip=0;

  return;
}

void Walker :: initRand(int rank){
   //Initializing random number generator, one for each node
   ///////////////////////////////////////
   int seed[4];
   int p1, p2; 
   ifstream Primes("INPUT/Primes");
   if (Primes.is_open()){
     for(int i=0;i<=rank;i++){             
       Primes >> p1 >> p2 ;
     }   
   } else cerr << "PROBLEM: Unable to open Primes" << endl;
   Primes.close();

   ifstream input("INPUT/seed.in");
   string property;
   if (input.is_open()){
     while ( !input.eof() ){
       input >> property;
       if( property == "RANDOMSEED" ){
	 input >> seed[0] >> seed[1] >> seed[2] >> seed[3];
	 _rnd.SetRandom(seed,p1,p2);
       }   
     }   
     input.close();
   } else cerr << "PROBLEM: Unable to open seed.in" << endl;
   //////////////////////////////////////

   return;
}

void Walker :: inittabpip(){//FT: mod noexp
  _tabpip =  VectorXd::Zero(L);//FT: zeros ATTENTION, _tabpip initilized two times
  for(int i=0;i<L;i++){
    if(_iconf[i]!=0){
      _tabpip[i]=_tabpip[i]+_vpot[0]*_iconf[i];
    }
    for(int k=0; k<_L_Jastrow-1; k++){
      for(int j=0; j<_imulti[k]; j++){
	      if(_iconf[_ivic(i,j,k)]!=0){
	        _tabpip[i]=_tabpip[i]+_vpot[_distances(i,_ivic(i,j,k))]*_iconf[_ivic(i,j,k)];
	      }
      }	
    }
  }
  return;
}

bool Walker :: Check_boson_numbers(){
  int Nactual=0;
  for(const auto & i : _iconf){
    if(i<0){
      cout<<"can't have negative bosons!"<<endl;
      return false;
    }
    Nactual+=i;
  }
  if(Nactual!=_Nbosons){
    cout<<"Nbosons is not constant!"<<endl;
    return false;
  }
  return true;
}

bool Walker :: Metropolis_step_NN_SpinFlip(){//FT:mod bosons moves
  
  //this->Check_boson_numbers();

  _tot_SpinFlip += 1;                                      
  _lowering_index = _rnd.RandInt(0,L);                 
                                                                   

  if(_iconf[_lowering_index]>0){           
       
    _where_to_move = _rnd.RandInt(0,_imulti[0]);//
    _raising_index  = _ivic(_lowering_index,_where_to_move,0);             
    if ( _rnd.Rannyu()<=pow( exp(_tabpip[_raising_index]-_tabpip[_lowering_index]+_costtabpip),2)*_iconf[_lowering_index]/(_iconf[_raising_index]+1.0)){                           
      //appo+=compute_Jastrow();//FT: comput denominator of jastrow/jastrow	    
     
      _count_accept_SpinFlip += 1;                          
      _iconf[_raising_index]  +=  1;
      _iconf[_lowering_index] += -1;  
     
      //appo=compute_Jastrow()/appo;//FT: full jastrow/jastrow
      //appo2=exp(_tabpip[_raising_index]-_tabpip[_lowering_index]+_costtabpip);//compute J/J using tabpip, not here it is not yet updated
      //if(fabs(appo-appo2)>1e-6) cout<<"amplitude discrepancy witha and without tabpip"<<appo<<"		"<<appo2<<endl;  

      // Update tabpip   
      for(int i_new=0;i_new<L;i_new++){
        _tabpip[i_new]=_tabpip[i_new]+_vpot[_distances(_raising_index,i_new)]-_vpot[_distances(_lowering_index,i_new)];                                                             
      }
      return true;                                                              
    }                                                                                 
    else{
      return false;
    }
  }
  else{
   return false;
  }
}

bool Walker :: Metropolis_step_LR_SpinFlip(){//FT: NEVER TESTED

  //this->Check_boson_numbers();//Use for testing

  _tot_SpinFlip += 1;
  _lowering_index = _rnd.RandInt(0,L);


  if (_iconf[_lowering_index]>0){
    _distance_to_move=_rnd.RandInt(0, N_distances);//FT: extract d
    _where_to_move = _rnd.RandInt(0,_imulti[_distance_to_move]);//FT: exctract k
    _raising_index  = _ivic(_lowering_index,_where_to_move,_distance_to_move);
    if ( _rnd.Rannyu()<=pow( exp(_tabpip[_raising_index]-_tabpip[_lowering_index]+_costtabpip),2)*_iconf[_lowering_index]/(_iconf[_raising_index]+1.0)){

      _count_accept_SpinFlip += 1;
      _iconf[_raising_index]  +=  1;
      _iconf[_lowering_index] += -1;

      // Update tabpip
      for(int i_new=0;i_new<L;i_new++){
        _tabpip[i_new]=_tabpip[i_new]+_vpot[_distances(_raising_index,i_new)]-_vpot[_distances(_lowering_index,i_new)];
      }
      return true;
    }
    else{
      return false;
    }
  }
  else{
    return false;
  }
}

/*
bool Walker :: Metropolis_step_NN_SpinFlip(){//FT:mod bosons moves

  _tot_SpinFlip += 1;
  _where_to_move = _rnd.RandInt(0,_imulti[0]);
  _lowering_index = _rnd.RandInt(0,L);
  _raising_index  = _ivic(_lowering_index,_where_to_move,0);

  if (_iconf[_lowering_index]<0 or _iconf[_raising_index]>0){
    return false; //The move is not possible
  }
  else{

//    double DEBUG_old_jastrow_amp = compute_Jastrow();
//    double DEBUG_old_jastrow_ratio = (_tabpip[_raising_index]/_tabpip[_lowering_index])*_costtabpip;

    if ( _rnd.Rannyu()<=pow( exp(_tabpip[_raising_index]-_tabpip[_lowering_index]+_costtabpip),2) ){ 

      _count_accept_SpinFlip += 1;
      _iconf[_raising_index]  +=  1; 
      _iconf[_lowering_index] += -1; 

      // Update tabpip 
      for(int i_new=0;i_new<L;i_new++){
	_tabpip[i_new]=_tabpip[i_new]+_vpot[_distances(_raising_index,i_new)]-_vpot[_distances(_lowering_index,i_new)];
      }

//      if( abs( DEBUG_old_jastrow_ratio - (compute_Jastrow()/DEBUG_old_jastrow_amp) )>1.e-8 ){
//  	cout<<endl<<"Fast update Jastrow ratio: "<< DEBUG_old_jastrow_ratio  <<" ; Jastrow ratio : "<< compute_Jastrow()/DEBUG_old_jastrow_amp <<endl<<endl;
//      }

      return true;
    }
    else{
      return false;
    }
  }
}
*/

void Walker :: local_energy(){//FT: mod new local en

  _local_energy = 0.;
  
  for(_l_index=0;_l_index<L;_l_index++){
    if(_iconf[_l_index]>0){
      _local_energy+=_UonT*_iconf[_l_index]*(_iconf[_l_index]-1);
      for(int NN_move=0;NN_move<(_imulti[0]);NN_move++){ 
        _m_index = _ivic(_l_index,NN_move,0);//FT: var che contiene volta per volta gli indici di tutti i neighbour di L a primi vicini
        _local_energy -=(_iconf[_l_index]*exp(-_tabpip[_l_index]+_tabpip[_m_index]+_costtabpip));//FT: note that there is a factor $sqrt(n_k+1) up and down which simplifies
      }
    }
  }

  return;
}


double Walker :: get_energy(){
   return _local_energy;
}

double Walker :: get_NN_SpinFlip_acceptance(){
  return _count_accept_SpinFlip/max(1.*_tot_SpinFlip,1.);
}


void Walker :: compute_O_x_vpot(){
  _O_x_vpot.setZero();
  for(int i=0;i<L;i++){
    _O_x_vpot[0] += 0.5*(_iconf[i])*(_iconf[i]);
    for(int k=0; k<_L_Jastrow-1; k++){
      for(int j=0; j<_imulti[k]; j++){
	      _O_x_vpot[ k+1 ] += 0.5*(_iconf[i])*(_iconf[_ivic(i,j,k)]);
      }	
    }
  }

  double DEBUG_old_jastrow_amp = compute_Jastrow();
  for(int k=0; k<_L_Jastrow; k++){
    _vpot[k] +=  0.00001;
    cout<<"Ox Jastrow: "<<_O_x_vpot[k]<<"  "<<(1./DEBUG_old_jastrow_amp)*(compute_Jastrow()-DEBUG_old_jastrow_amp)/0.00001<<endl;
    _vpot[k] += -0.00001;
  }

  return;
}


void Walker :: compute_O_x(VectorXd & O_x_in){

  O_x_in.setZero();
  //Jastrow part
  for(int i=0;i<L;i++){
    O_x_in[0] += 0.5*(_iconf[i])*(_iconf[i]);
    for(int k=0; k<_L_Jastrow-1; k++){
      for(int j=0; j<_imulti[k]; j++){
	      O_x_in[ k+1 ] += 0.5*(_iconf[i])*(_iconf[_ivic(i,j,k)]);
      }	
    }
  }

  return;
}


void Walker :: print_tabpip(){
  cout<<"Tabpip"<<endl;
  for(int i=0; i<L; i++){
    cout<<_tabpip[i]<<endl;//FT: attention now it is not the expoential
  }
  return;
}


void Walker :: print_iconf(){
  cout<<"iconf"<<endl; 
  for(int i=0; i<Lx; i++){
    for(int j=0; j<Ly; j++){
      std::cout<<_iconf[i*Ly+j]<<"  ";
    }
    std::cout<<std::endl;
  }

  return;
}

void Walker :: set_iconf(int* iconf_new){
  for(int i=0; i<L; i++){ 
    _iconf[i]=iconf_new[i];
  }
  return;
}


double Walker :: compute_Jastrow(){
  double amp_J = 0.;
  for(int i=0;i<L;i++){
    amp_J += 0.5*(_iconf[i])*(_iconf[i])*_vpot[0];
    for(int k=0; k<_L_Jastrow-1; k++){
      for(int j=0; j<_imulti[k]; j++){
	     amp_J += 0.5*(_iconf[i])*(_iconf[_ivic(i,j,k)])*_vpot[k+1];
      }
    }
  }
  return exp(amp_J);
}

void Walker :: compute_Jastrow_test(int n){
  double amp_J = 0.;
  double res=0;
  for(int k=0;k<n; k++ ){
    for(int i=0;i<L;i++){
      amp_J += 0.5*(_iconf[i])*(_iconf[i])*_vpot[0];
      for(int k=0; k<_L_Jastrow-1; k++){
        for(int j=0; j<_imulti[k]; j++){
	       amp_J += 0.5*(_iconf[i])*(_iconf[_ivic(i,j,k)])*_vpot[k+1];
        }
      }
    }
    res=exp(amp_J);
    amp_J=0;
  }
  
}

void Walker :: compute_Jastrow_nosym_test(int n){
  
  double amp_J = 0.;
  Eigen::VectorXd conf = _iconf.cast<double>();
  for(int i=0;i<n; i++ ){
    //amp_j=exp(_iconf.cast<double>().transpose()*_fake_vij.selfadjointView<Eigen::Upper>()*_iconf.cast<double>());
    //double amp_j = std::exp(_iconf.cast<double>().dot(_fake_vij.selfadjointView<Eigen::Upper>() * _iconf.cast<double>()));
    amp_J=exp(conf.transpose() * _fake_vij.selfadjointView<Eigen::Upper>() * conf);
  }
  
}


Walker :: Walker(){}

Walker :: ~Walker(){
}



/******************** ALL RIGHTS RESERVED ***********************
*****************************************************************
    _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/  Scuola 
   _/        _/    _/       _/       _/  _/   Internazionale
  _/_/_/    _/    _/_/_/   _/_/_/   _/_/_/    Superiore di
     _/    _/        _/       _/   _/  _/     Studi 
_/_/_/    _/    _/_/_/   _/_/_/   _/  _/      Avanzati 
*****************************************************************
*****************************************************************/
