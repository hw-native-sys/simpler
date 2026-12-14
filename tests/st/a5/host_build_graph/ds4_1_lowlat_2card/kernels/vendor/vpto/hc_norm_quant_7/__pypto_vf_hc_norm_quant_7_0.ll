; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmin.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_hc_norm_quant_7_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 4224
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 4352
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 18688
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %66, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %67

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %12 = getelementptr bfloat, ptr addrspace(6) %5, i64 0
  %13 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 20)
  %14 = extractvalue { <256 x i1>, i32 } %13, 0
  %15 = extractvalue { <256 x i1>, i32 } %13, 1
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %17 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %11, i32 16, <256 x i1> %10)
  %18 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %10, i32 1)
  %19 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.000000e+01, <256 x i1> %10, i32 1)
  %20 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x47EFFFFFE0000000, <256 x i1> %10, i32 1)
  br label %21

21:                                               ; preds = %63, %9
  %22 = phi i64 [ %64, %63 ], [ 0, %9 ]
  %23 = icmp slt i64 %22, %1
  br i1 %23, label %24, label %65

24:                                               ; preds = %21
  %25 = mul i64 %22, 320
  %26 = trunc i64 %25 to i32
  %27 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %17, i32 %26, <256 x i1> %14)
  %28 = mul i64 %22, 256
  %29 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %3, <64 x i32> %27, <256 x i1> %14)
  %30 = call <64 x float> @llvm.hivm.vcmin.s.x.v64f32(<64 x float> %29, <256 x i1> %14)
  %31 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %30, <256 x i1> %10, i32 1)
  %32 = call <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float> %31, <64 x float> %20, <256 x i1> %10)
  %33 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %29, <64 x float> %32, <256 x i1> %14)
  %34 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %33, <256 x i1> %14)
  %35 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %34, <256 x i1> %10, i32 1)
  %36 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %35, <64 x float> %32, <64 x float> %19, <256 x i1> %10)
  %37 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %36, float 0x3F299999A0000000, <256 x i1> %10)
  %38 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %37, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %39 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %18, <64 x float> %38, <256 x i1> %10)
  %40 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %39, <256 x i1> %10)
  br label %41

41:                                               ; preds = %45, %24
  %42 = phi i16 [ %62, %45 ], [ 0, %24 ]
  %43 = phi ptr addrspace(6) [ %54, %45 ], [ %12, %24 ]
  %44 = icmp slt i16 %42, 4
  br i1 %44, label %45, label %63

45:                                               ; preds = %41
  %46 = sext i16 %42 to i64
  %47 = mul i64 %46, 64
  %48 = add i64 %28, %47
  %49 = mul i64 %48, 2
  %50 = getelementptr i8, ptr addrspace(6) %4, i64 %49
  %51 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %50, i32 0, i32 14, i32 0)
  %52 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %43, i32 128, i32 14, i32 1)
  %53 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %52, 0
  %54 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %52, 1
  %55 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %51, <256 x i1> %16, i32 0)
  %56 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %53, <256 x i1> %16, i32 0)
  %57 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %55, <64 x float> %40, <256 x i1> %10)
  %58 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %56, <256 x i1> %10)
  %59 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %58, <256 x i1> %10, i32 0, i32 0, i32 0)
  %60 = mul i64 %48, 2
  %61 = getelementptr i8, ptr addrspace(6) %0, i64 %60
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %59, ptr addrspace(6) %61, i32 0, i32 7, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %62 = add i16 %42, 1
  br label %41

63:                                               ; preds = %41
  call void @llvm.hivm.mem.bar.vv.all()
  %64 = add i64 %22, 1
  br label %21

65:                                               ; preds = %21
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %65
  %66 = add i64 %7, 1
  br label %6, !llvm.loop !1

67:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
