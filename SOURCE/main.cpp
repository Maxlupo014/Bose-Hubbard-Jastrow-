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
#include <string>
#include <vector>
#include <cmath>
#include <Eigen>
//#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/CXX11/Tensor>
#include <mpi.h>
#include <chrono>

#include "distances.h"
#include "random.h"
#include "walker.h"

using Eigen::VectorXd;
using Eigen::MatrixXd;
using Eigen::ArrayXi;
using Eigen::ArrayXXi;
using Eigen::SelfAdjointEigenSolver;
using namespace std;


int main (int argc, char *argv[]){

   MPI_Init(&argc,&argv);
   int numprocs, rank;
   MPI_Comm_size(MPI_COMM_WORLD, &numprocs); 
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);

   const clock_t begin_time = clock();

   if(rank==0){
     cout<<"Starting"<<endl<<endl;
   }

   ArrayXi imulti(N_distances);
   Eigen::Tensor<int, 3> ivic(L, Imaxmulti, N_distances);
   ArrayXXi distances(L,L);

   
   if(rank==0){
     cout<<"Reading distances (ivic)"<<endl<<endl;

     //std::ifstream ivict_file("ivic.dat");
     std::ifstream ivict_file("INPUT/ivic.dat");
     if (!ivict_file.is_open()) {
       std::cerr << "Unable to open ivic file" << std::endl;
       return 1; // Return an error code	
     }

     int value;
     for (int i = 0; i < L; ++i) {
	     for (int j = 0; j < Imaxmulti; ++j) {
	       for (int k = 0; k < N_distances; ++k) {
	         if (!(ivict_file >> value)) {
	           std::cerr << "Error reading values from ivic.dat" << std::endl;
	           return 1; // Return an error code	
	         }
	         ivic(i, j, k) = value;
	       }
	     }
      }

     for(int i=0;i<L;i++){
 	     for(int j=0;j<L;j++){  
	       if (!(ivict_file >> value)) {
	         std::cerr << "Error reading values from ivic.dat" << std::endl;
	         return 1; // Return an error code		     
	       }
 	       distances(i,j) = value;
        }
      }

      for(int i=0;i<N_distances;i++){
	      if (!(ivict_file >> value)) {
	        std::cerr << "Error reading values from ivic.dat" << std::endl;
	        return 1; // Return an error code		     
	      }
        imulti[i] = value;
      }

      ivict_file.close();

   }

   MPI_Bcast(imulti.data(),N_distances,MPI_INT,0,MPI_COMM_WORLD);
   MPI_Bcast(ivic.data(),L*Imaxmulti*N_distances,MPI_INT,0,MPI_COMM_WORLD);
   MPI_Bcast(distances.data(),L*L,MPI_INT,0,MPI_COMM_WORLD);


   int N, M, nsparse_ave, N_therm, nscra, n_iterations_SR;//FT: mod
   double gamma, filling, UonT;
   int L_Jastrow ;
   double * vpot = new double[N_distances+1];//FT: why this is not made with eigen

   //cout<<"Give to the program:
   //filling (filling of the lattice -> N particles / N sites) 
   //N (# of total steps in unit of nsparse_ave for each walker), 
   //M (# of walkers), 
   //nsparse_ave (number of tried Metropolis steps between two measurements), 
   //N_therm (# of termalization steps in unit of nsparse_ave for each walker), 
   //nscra (after how many single steps you recalculate the jastrow tab from scratch), 
   //gamma (learning rate), 
   //n_iterations_SR (iterations of Stochastic reconfigurations);
   //ifstream file_in("input.dat");
   ifstream file_in("INPUT/input.dat");
   file_in>>filling>>UonT>>N>>M>>nsparse_ave>>N_therm>>nscra>>gamma>>n_iterations_SR;//FT:mod
   file_in.close();

   if(M%numprocs==0){
     M = M / numprocs;
   }
   else{
     M = 1 + (M / numprocs); 
   }
   vector <int> count_scra(M);

   //ifstream vpot_in("input_Jastrow.dat");
   ifstream vpot_in("INPUT/input_Jastrow.dat");
   vpot_in>>L_Jastrow;
   for(int i=0; i<L_Jastrow; i++){
     vpot_in>>vpot[i];
   }
   for(int i=L_Jastrow; i<N_distances+1; i++){
     vpot[i] = 0.;
   }
   vpot_in.close();

   if(rank==0){
     cout<<"All input read!!!"<<endl<<endl;
   }

   vector <Walker> wlkrs(M);
   for(int j=0; j<M; j++){
     (wlkrs[j]).initRand(rank*M+j);
   }


   if (n_iterations_SR<=1){ //You will NOT perform SR!

     if(rank==0){
       cout<<"Computing mean energy and other observables at fixed variational parameters"<<endl<<endl;
     }

     for(int j=0; j<M; j++){
       (wlkrs[j]).initialize(vpot, L_Jastrow, filling, UonT, imulti, ivic, distances );
       count_scra[j]=0;
     }
     
    //int nval=1000000;
    //auto start = std::chrono::high_resolution_clock::now();
    //wlkrs[0].compute_Jastrow_test(nval);
    //auto end = std::chrono::high_resolution_clock::now();
    //auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    //std::cout << "compute_Jastrow_test took " << duration << " ms" << std::endl;
    //
    //// Measure compute_Jastrow_nosym_test
    //start = std::chrono::high_resolution_clock::now();
    //wlkrs[0].compute_Jastrow_nosym_test(nval);
    //end = std::chrono::high_resolution_clock::now();
    //duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    //std::cout << "compute_Jastrow_nosym_test took " << duration << " ms" << std::endl;

     if(rank==0){
       cout<<"Inizialized!!!"<<endl<<endl;
     } 
 
     //Thermalization
     for(int j=0; j<M; j++){
       for(int i=0; i<N_therm*nsparse_ave; i++){
	       count_scra[j] += (wlkrs[j]).Metropolis_step_NN_SpinFlip();//FT: mod
       }
       if(count_scra[j]>=nscra){
	       (wlkrs[j]).inittabpip();//FT: mod
	       count_scra[j]=0;
       }
     }

     if(rank==0){
       cout<<"Thermalized!!!"<<endl<<endl;
     }

     std::string result;
     if (argc == 1) {
       result = "";
     } else if (argc > 1) {
       result = std::string("./") + argv[1] + std::string("/");
     }

     ofstream file_out_energy(result + std::string("energy_raw.dat"));
     

     double energy_measured=0.;
     double tot_energy_measured=0.;


     int print_index = N/20;//FT: questo è solo per ridurre il numero di stampe su terminale
     for(int i=0; i<N; i++){//FT: questo è il numero di steps in unit di sparseave
       if(rank==0 and i%(print_index)==0){
	       cout<<i<<" of "<<N<<endl;
       }

       energy_measured=0.;
       tot_energy_measured=0.;
       

       for(int j=0; j<M; j++){
    	   for(int single_step=0; single_step<nsparse_ave; single_step++){
	         count_scra[j] += (wlkrs[j]).Metropolis_step_NN_SpinFlip();
	       }
	       if(count_scra[j]>=nscra){
	         (wlkrs[j]).inittabpip();
	         count_scra[j]=0;
	       }
   
	       (wlkrs[j]).local_energy();
	       energy_measured += (wlkrs[j]).get_energy();

       }

       MPI_Reduce(&energy_measured,&tot_energy_measured,1,MPI_DOUBLE,MPI_SUM,0.,MPI_COMM_WORLD);

       if(rank==0){
	       file_out_energy<<tot_energy_measured/(M*numprocs)<<endl;//FT: questa è una media sui sui walker e sui numprc, se questi conicidono allora M=1 ed è una media sui numproc. quindi non sto stampando valori istantanei? INVECE SI MA LAVORA CON UN PROC E m=1
       }
     }

     if(rank==0){
       cout<<endl<<"Acceptance spin-flip : ";
       cout<<(wlkrs[0]).get_NN_SpinFlip_acceptance()<<endl<<endl;		 
     }

     file_out_energy.close();

   }
   else{ //In this case you DO perform Stochastic reconfiguration!

     if(rank==0){
       cout<<"Optimizing the wave function"<<endl<<endl;
     }

     int SR_parameters = L_Jastrow ;//FT: ATTENTION, larges distance set to zero and not evolved, so the input_LJastrow file takes one distance less so that is not evolved by SR and remains zero
     VectorXd O_local = VectorXd::Zero(SR_parameters);
     VectorXd O_mean = VectorXd::Zero(SR_parameters);
     VectorXd e_O_mean = VectorXd::Zero(SR_parameters);
     MatrixXd S_mean = MatrixXd::Zero(SR_parameters,SR_parameters);
     VectorXd global_O_mean = VectorXd::Zero(SR_parameters);
     VectorXd global_e_O_mean = VectorXd::Zero(SR_parameters);
     MatrixXd global_S_mean = MatrixXd::Zero(SR_parameters,SR_parameters);
     VectorXd d_alpha = VectorXd::Zero(SR_parameters);

     ofstream file_out_energy("energy_SR.dat", std::ofstream::app);
     ofstream file_out_params("params_SR.dat", std::ofstream::app);

     for(int time_step=0; time_step<n_iterations_SR; time_step++){

       for(int j=0; j<M; j++){
         (wlkrs[j]).initialize(vpot, L_Jastrow, filling, UonT, imulti, ivic, distances );
	       count_scra[j]=0;
       }

       //Thermalization
       for(int j=0; j<M; j++){
	       for(int i=0; i<N_therm*nsparse_ave; i++){
	         count_scra[j] += (wlkrs[j]).Metropolis_step_NN_SpinFlip();
	       }
	       if(count_scra[j]>=nscra){
	         (wlkrs[j]).inittabpip();
	         count_scra[j]=0;
	       }
       }

       double e_mean = 0.;
       O_mean.setZero();
       e_O_mean.setZero();
       S_mean.setZero();
       double global_e_mean = 0.;
       global_O_mean.setZero();
       global_e_O_mean.setZero();
       global_S_mean.setZero();

       for(int i=0; i<N; i++){
	       for(int j=0; j<M; j++){
	         for(int single_step=0; single_step<nsparse_ave; single_step++){
	           count_scra[j] += (wlkrs[j]).Metropolis_step_NN_SpinFlip();
	         }
      
	         if(count_scra[j]>=nscra){
	           (wlkrs[j]).inittabpip();
	           count_scra[j]=0;
	         }
      
	         (wlkrs[j]).local_energy();
	         (wlkrs[j]).compute_O_x(O_local);
	         /////////
	         // DEBUG TO CHECK DERIVATIVES
	         //(wlkrs[j]).compute_O_x_vpot();
	         /////////
	         
	         e_mean += (wlkrs[j]).get_energy();
	         O_mean += O_local;
	         e_O_mean += O_local*(wlkrs[j]).get_energy();
	         S_mean += O_local*O_local.transpose();
      
	       }
       }

       MPI_Reduce(&e_mean,&global_e_mean,1,MPI_DOUBLE,MPI_SUM,0.,MPI_COMM_WORLD);
       MPI_Reduce(O_mean.data(),global_O_mean.data(),SR_parameters,MPI_DOUBLE,MPI_SUM,0.,MPI_COMM_WORLD);
       MPI_Reduce(e_O_mean.data(),global_e_O_mean.data(),SR_parameters,MPI_DOUBLE,MPI_SUM,0.,MPI_COMM_WORLD);
       MPI_Reduce(S_mean.data(),global_S_mean.data(),(SR_parameters)*(SR_parameters),MPI_DOUBLE,MPI_SUM,0.,MPI_COMM_WORLD);

       if(rank==0){
	       global_e_mean = global_e_mean / (N*M*numprocs);
	       global_O_mean = global_O_mean / (N*M*numprocs);
	       global_e_O_mean = global_e_O_mean / (N*M*numprocs);
	       global_S_mean = global_S_mean / (N*M*numprocs);
      
	       global_e_O_mean = -global_e_O_mean + global_O_mean*global_e_mean;
	       global_S_mean = global_S_mean - global_O_mean*global_O_mean.transpose();
	       global_S_mean = global_S_mean + 0.0001*MatrixXd::Identity(SR_parameters, SR_parameters);
      
	       d_alpha = global_S_mean.llt().solve(global_e_O_mean);
      
	       cout<<time_step+1<<" / "<<n_iterations_SR<<endl;
	       file_out_energy<<global_e_mean<<endl;
	       int conta_pars = 0;
	       for(int i=0; i<L_Jastrow; i++){
	        file_out_params<<vpot[i]<<"  ";
	        vpot[i] += d_alpha[conta_pars]*gamma;
	        conta_pars += 1;
	       }
	       file_out_params<<endl;
      
	       cout<<"Acceptance spin-flip : ";
	       cout<<(wlkrs[0]).get_NN_SpinFlip_acceptance()<<endl<<endl;
       }

       MPI_Bcast(vpot,L_Jastrow,MPI_DOUBLE,0,MPI_COMM_WORLD);
      
     }

     file_out_energy.close();
     file_out_params.close();

   }
   
   if(rank==0){
     cout<<"Finished"<<endl<<endl;
     cout << float( clock () - begin_time ) /  CLOCKS_PER_SEC << endl << endl;
   }


   delete [] vpot;

   MPI_Barrier(MPI_COMM_WORLD);
   MPI_Finalize();
   return 0;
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
