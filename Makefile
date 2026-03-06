CXXFLAGS := $(CXXFLAGS) -std=c++17 -O3 -Wall -I  /usr/include/eigen3/Eigen -I /usr/include/eigen3
#CXXFLAGS := $(CXXFLAGS) -std=c++17 -O3 -Wall -I  /usr/include/eigen3/Eigen -I /usr/include/eigen3 -DEIGEN_USE_MKL_ALL
#CXXFLAGS := $(CXXFLAGS) -fno-elide-constructors -std=c++17 -O3 -Wall 

CXX := g++  
CXX2 := mpicxx
src_file :=  main.cpp walker.cpp random.cpp#armadillo.cpp 
obj_file := $(patsubst %.cpp, %.o, $(src_file)) #alternatively $(src_file:.cpp=.o)

EXECUTABLE := main.out

VPATH=./SOURCE/
OBJPATH=./OBJECTS/

source := $(patsubst %.cpp, $(VPATH)%.cpp, $(src_file)) 
objects := $(patsubst %.o, $(OBJPATH)%.o, $(obj_file)) 


all : $(objects)						
	@echo $(obejcts)
	$(CXX2) $(objects) -o $(EXECUTABLE) $(CXXFLAGS) #g++ .o files -o main.out flags
	
$(OBJPATH)%.o : %.cpp	
	
	$(CXX2) -c $< -o $@ $(CXXFLAGS)  

.PHONY: clean 
clean:
	rm $(OBJPATH)*.o $(EXECUTABLE) 

remove: 
	rm energy_SR.dat params_SR.dat
###########################################

#https://www.gnu.org/software/make/manual/html_node/Directory-Search.html#Directory-Search
