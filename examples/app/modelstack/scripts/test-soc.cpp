#include "../entry/src/main/cpp/soc.h"
#include <iostream>
int main(int argc, char** argv)
{
    int failures = 0;
    for (int i = 1; i < argc; ++i) {
        auto soc = dock::ReadSoc(argv[i]);
        std::cout << argv[i] << " " << soc << std::endl;
        failures += soc.empty();
    }
    return failures;
}
