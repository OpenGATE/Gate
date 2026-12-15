#ifndef GATEFIXEDFORCEDDETECTIONPROJECTOR_HH
#define GATEFIXEDFORCEDDETECTIONPROJECTOR_HH

#include <rtkJosephForwardProjectionImageFilter.h>
#include "GateFixedForcedDetectionFunctors.hh"

/* The Joseph forward projector of RTK is customized with functions. This class
 keeps the GATE functors and sets functions which call them. */
template<class TProjectedValueAccumulation>
class ITK_EXPORT GateFixedForcedDetectionProjector: public rtk::JosephForwardProjectionImageFilter<
    itk::Image<float, 3>, itk::Image<float, 3> >
  {
public:
  /** Standard class typedefs. */
  typedef GateFixedForcedDetectionProjector Self;
  typedef rtk::JosephForwardProjectionImageFilter<itk::Image<float, 3>, itk::Image<float, 3> > Superclass;
  typedef itk::SmartPointer<Self> Pointer;
  typedef itk::SmartPointer<const Self> ConstPointer;

  /** Method for creation through the object factory. */
  itkNewMacro(Self)
  ;

  /** Run-time type information (and related methods). */
  itkTypeMacro(GateFixedForcedDetectionProjector, JosephForwardProjectionImageFilter)
  ;

  /** Access to the GATE functors. */
  GateFixedForcedDetectionFunctor::InterpolationWeightMultiplication & GetInterpolationWeightMultiplication()
    {
    return m_InterpolationWeightMultiplicationFunctor;
    }
  TProjectedValueAccumulation & GetProjectedValueAccumulation()
    {
    return m_ProjectedValueAccumulationFunctor;
    }

protected:
  GateFixedForcedDetectionProjector()
    {
    this->SetInterpolationWeightMultiplication(FFDInterpolationWeightMultiplication);
    this->SetProjectedValueAccumulation(FFDProjectedValueAccumulation);
    }

  /* Ray casts with the types of the functions below so that their calls are
   inlined, which is much faster than calls through std::function. */
  void ThreadedGenerateData(const OutputImageRegionType & region, rtk::ThreadIdType threadId) override
    {
    if (!this->template RayCastIfFunctionTypesAre<FFDInterpolationWeightMultiplicationType,
                                                  DefaultSumAlongRayType,
                                                  FFDProjectedValueAccumulationType>(region, threadId))
      Superclass::ThreadedGenerateData(region, threadId);
    }

private:
  /* Declared before the functions below which use them. */
  GateFixedForcedDetectionFunctor::InterpolationWeightMultiplication m_InterpolationWeightMultiplicationFunctor;
  TProjectedValueAccumulation m_ProjectedValueAccumulationFunctor;

  static constexpr auto FFDInterpolationWeightMultiplication =
      [](auto threadId, auto & filter, auto stepLengthInVoxel, auto weight, auto p, auto i) {
        return static_cast<Self &>(filter).m_InterpolationWeightMultiplicationFunctor(
            threadId, stepLengthInVoxel, weight, p, i);
      };
  typedef std::remove_const_t<decltype(FFDInterpolationWeightMultiplication)> FFDInterpolationWeightMultiplicationType;

  /* Explicit types because RTK passes {} for rays which miss the volume. */
  static constexpr auto FFDProjectedValueAccumulation =
      [](rtk::ThreadIdType threadId, auto & filter, const InputPixelType & input, OutputPixelType & output,
         const OutputPixelType & rayCastValue, const VectorType & stepInMM, const PointType & pixel,
         const VectorType & pixelToSource, const PointType & nearest, const PointType & farthest) {
        /* For these rays, RTK passes a null step and null points. The functors
         use the nearest and farthest points as photon position, so they get
         the pixel position instead. */
        const bool miss = (stepInMM.GetSquaredNorm() == 0.);
        static_cast<Self &>(filter).m_ProjectedValueAccumulationFunctor(
            threadId, input, output, rayCastValue, stepInMM, pixel.GetVectorFromOrigin(), pixelToSource,
            (miss ? pixel : nearest).GetVectorFromOrigin(), (miss ? pixel : farthest).GetVectorFromOrigin());
      };
  typedef std::remove_const_t<decltype(FFDProjectedValueAccumulation)> FFDProjectedValueAccumulationType;
  };

#endif
