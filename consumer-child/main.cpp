import std;
import np;

int main() {
    np::Mat<double> a = { 1.0, 2.0, 3.0 };
    if (np::compat::sum(a) != 6.0) return 1;
    const np::Mat<double> s = np::compat::sin(a);
    return s.size() == 3 ? 0 : 2;
}
