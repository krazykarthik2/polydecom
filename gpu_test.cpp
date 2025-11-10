#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>

int main() {
    try {
        // Choose an Intel GPU if available, else fallback to CPU
        sycl::queue q(sycl::default_selector_v);

        std::cout << "Running on device: "
                  << q.get_device().get_info<sycl::info::device::name>()
                  << "\n";

        constexpr size_t N = 1024;
        std::vector<float> A(N, 1.0f), B(N, 2.0f), C(N, 0.0f);

        {
            sycl::buffer<float> bufA(A.data(), sycl::range<1>(N));
            sycl::buffer<float> bufB(B.data(), sycl::range<1>(N));
            sycl::buffer<float> bufC(C.data(), sycl::range<1>(N));

            q.submit([&](sycl::handler& h) {
                auto a = bufA.get_access<sycl::access::mode::read>(h);
                auto b = bufB.get_access<sycl::access::mode::read>(h);
                auto c = bufC.get_access<sycl::access::mode::write>(h);

                h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
                    c[i] = a[i] + b[i];
                });
            });
        }

        // Verify results
        bool ok = true;
        for (size_t i = 0; i < N; i++) {
            if (C[i] != 3.0f) {
                ok = false;
                break;
            }
        }

        if (ok)
            std::cout << "Success! C[0] = " << C[0] << " (expected 3)\n";
        else
            std::cout << "Error in computation.\n";

        return 0;
    } catch (sycl::exception const &e) {
        std::cerr << "SYCL exception caught: " << e.what() << "\n";
        return 1;
    }
}
