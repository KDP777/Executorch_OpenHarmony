#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <iostream>
#include <fstream>

using namespace ::executorch::extension;
using namespace std;


int main(int argc, char* argv[]) {
    // Load the model
    Module module("/mnt/ext1/workshop/OHOS_executorch/pytorch_python/CNN_TestModel.pte");
    cout<<"Model Load Success!"<<endl;

    // Load test Data
    float data [28*28];
    ifstream dataIn("/mnt/ext1/workshop/OHOS_executorch/pytorch_python/input_tensor1.bin", ios::in | ios::binary);
    dataIn.read((char*) &data, sizeof(data));

    auto tensor = from_blob(data, {1,1,28,28});
    
    cout<<"here!"<<endl;
    // Perform an inference.
    const auto result = module.forward(tensor);

    if (result.ok()) {
        // Retrieve the output data.
        const auto output = result->at(0).toTensor().const_data_ptr<float>();
        cout<<output[0]<<endl;
        cout<<output[1]<<endl;
        cout<<output[2]<<endl;
        cout<<output[3]<<endl;
        cout<<output[4]<<endl;
        cout<<output[5]<<endl;
        cout<<output[6]<<endl;
        cout<<output[7]<<endl;
        cout<<output[8]<<endl;
        cout<<output[9]<<endl;
        std::cout << "Inference Success!" << std::endl;
    }

    return 1;

}