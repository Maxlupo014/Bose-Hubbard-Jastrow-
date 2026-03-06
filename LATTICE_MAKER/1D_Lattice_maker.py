import numpy as np

L = 14
two_L = 2*L

# imulti and ivic
imulti = 2*np.ones(L//2).astype(int) # In an even linear chain you have 2 neighbours at each distance < L/2, one at L/2
imulti[-1] = 1

ivic = np.zeros((L,2,L//2)).astype(int) #Even linear chain: L/2 independent distances!

for i in range(L):
    ivic[i,0,-1] = (i+L//2)%L
    for k in range(L//2-1):
        ivic[i,0,k]= (i+k+1)%L
        ivic[i,1,k]= (i-k-1)%L

distances=np.zeros((L,L))
distances=np.tile(np.arange(L,dtype=int),(L,1))
distances=np.abs(distances-np.transpose(distances)-np.rint((distances-np.transpose(distances))/float(L))*L)
distances=distances.astype(int)

with open("../distances.h", "w") as file:
    file.write("//Lattice distances constants\n\n")
    file.write("#ifndef __Distances__\n")
    file.write("#define __Distances__\n\n")
                    
    file.write("constexpr int L = "+str(L)+";\n")
    file.write("constexpr int two_L = "+str(two_L)+";\n")
    file.write("constexpr int Imaxmulti = "+str(2)+";\n")
    file.write("constexpr int N_distances = "+str(L//2)+";\n\n")
                                        
    file.write("#endif // __Distances__\n\n")
                                                
print("File \"distances.h\" edited \n\n")
                                                    
                                                            
with open("../ivic.dat", "w") as file:
    for i in range(ivic.shape[0]):
        np.savetxt(file, ivic[i,:,:], fmt='%i', delimiter='\t')
        file.write("\n")
    file.write("\n\n\n")
    np.savetxt(file, distances, fmt='%i', delimiter='\t')
    file.write("\n\n\n")
    np.savetxt(file, imulti, fmt='%i', delimiter='\t')

print("File \"ivic.dat\" edited \n\n")

#  In this table the order of neighbours for each site is given by the order of the first site
print('\nOrdered Table of neighbours\n')
for k in range(L//2):
    print('At distance k=',k+1)
    for i in range(L):
        print(i+1,end='      ')
        for j in range(int(imulti[k])):
            print(ivic[i,j,k]+1,end='  ')
        print(' ')
